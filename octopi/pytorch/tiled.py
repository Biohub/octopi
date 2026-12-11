"""Tiled inference for pretrained networks that declare their own window geometry.

octopi's own models run through MONAI's ``sliding_window_inference`` (``Predictor``). Pretrained
easymode networks instead declare a ``window`` in their model config, describing how their
original implementation tiles a tomogram: a window size per axis and a margin at each side whose
predictions are discarded (because the network lacks context there, or, for slab networks, was
never trained on those output positions). This module runs such networks the same way:

* windows are placed so that their *central* parts (cores) tile the volume exactly once, and the
  volume is mirror-padded so every voxel lies in some core;
* test-time augmentation is applied per window, using the augmentation set of the original
  implementation, and averaged in probability space as easymode does;
* each window's core goes straight to a ``sink`` (e.g. the multi-label merge), so no per-model
  full-volume probability map is ever held;
* the window batch size is chosen from the measured memory of one window and the free GPU memory
  (never above the requested batch size); on CUDA out-of-memory the batch size, slices per call
  and finally the window size shrink, so the same defaults work on small GPUs. The run then
  resumes at the first window whose core has not reached the sink (or starts over, if the window
  itself shrank).

It also holds the input preprocessing those networks expect (normalization, XY resampling) and
the voxel-size tolerance check.
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# A tomogram whose voxel size is within this many Angstrom of a 10 A model's training voxel size
# is used as it is. The tolerance scales with the model's voxel size (30% of it).
VOXEL_SIZE_TOLERANCE = 3.0
REFERENCE_VOXEL_SIZE = 10.0


def voxel_size_tolerance(model_voxel_size: float) -> float:
    return VOXEL_SIZE_TOLERANCE * float(model_voxel_size) / REFERENCE_VOXEL_SIZE


def voxel_size_ok(tomo_voxel_size: float, model_voxel_size: float) -> bool:
    return abs(float(tomo_voxel_size) - float(model_voxel_size)) <= voxel_size_tolerance(model_voxel_size) + 1e-9


def check_voxel_size(tomo_voxel_size: float, model_voxel_size: Optional[float], name: str) -> None:
    """Raise if a tomogram is too far from the voxel size a pretrained model was trained at."""
    if not model_voxel_size:
        return
    tol = voxel_size_tolerance(model_voxel_size)
    if not voxel_size_ok(tomo_voxel_size, model_voxel_size):
        raise ValueError(
            f"Model '{name}' was trained at {model_voxel_size:g} A/px and accepts tomograms between "
            f"{model_voxel_size - tol:g} and {model_voxel_size + tol:g} A/px, but the tomograms are at "
            f"{tomo_voxel_size:g} A/px. Use a tomogram near {model_voxel_size:g} A/px (e.g. "
            f"--tomo-uri <algorithm>@{model_voxel_size:g}); 'octopi download --output-voxel-size' "
            f"can resample tomograms from the CryoET Data Portal."
        )
    print(f"Model '{name}': trained at {model_voxel_size:g} A/px, tomogram at {tomo_voxel_size:g} A/px "
          f"(within +-{tol:g} A: used as is).")


# ---------------------------------------------------------------------------------------------
# Test-time augmentation sets. Each op maps a (B, C, Z, Y, X) tensor; inverses undo it.
# 'easymode-3d' follows the order of easymode's 3D segmentation (rotations/flips that respect the
# Z anisotropy, including Z flips); 'ais' follows Ais (XY rotations, then the same with an X flip;
# never a Z flip, which 2.5D and slab networks were not trained for).

def _easymode3d_table():
    rot = [0, 2, 2, 0, 1, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 3]   # 90-degree XY rotations
    fy = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]    # then flip Y
    zy = [0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1]    # then rotate 180 degrees in the ZY plane
    return list(zip(rot, fy, zy))


def tta_ops(family: str, n: int) -> List[Tuple[Callable, Callable]]:
    ops = []
    if family == "easymode-3d":
        for k, fy, zy in _easymode3d_table()[:n]:
            def fwd(x, k=k, fy=fy, zy=zy):
                x = torch.rot90(x, k, dims=(3, 4))
                if fy:
                    x = torch.flip(x, dims=(3,))
                if zy:
                    x = torch.flip(x, dims=(2, 3))
                return x

            def inv(x, k=k, fy=fy, zy=zy):
                if zy:
                    x = torch.flip(x, dims=(2, 3))
                if fy:
                    x = torch.flip(x, dims=(3,))
                return torch.rot90(x, -k, dims=(3, 4))
            ops.append((fwd, inv))
    elif family == "ais":
        for i in range(min(n, 8)):
            k, fx = i % 4, i >= 4

            def fwd(x, k=k, fx=fx):
                x = torch.rot90(x, k, dims=(3, 4))
                return torch.flip(x, dims=(4,)) if fx else x

            def inv(x, k=k, fx=fx):
                if fx:
                    x = torch.flip(x, dims=(4,))
                return torch.rot90(x, -k, dims=(3, 4))
            ops.append((fwd, inv))
    else:
        raise ValueError(f"Unknown TTA family {family!r}.")
    return ops


TTA_MAX = {"easymode-3d": 16, "ais": 8}


# ---------------------------------------------------------------------------------------------
# Input normalization (easymode: computed once per tomogram, at its native sampling)

def global_stats(volume: torch.Tensor, method: str = "global_mad", n_slices: int = 32) -> Tuple[float, float]:
    """(center, scale) of a (Z, Y, X) volume: mean, and 1.4826*MAD ('global_mad') or std
    ('global_std'), over the central XY region (up to 64 px trimmed per side) of up to
    ``n_slices`` evenly spaced Z slices."""
    nz, ny, nx = volume.shape
    m = min(n_slices, nz)
    zidx = torch.linspace(0, nz - 1, m).long() if m > 1 else torch.zeros(1, dtype=torch.long)
    by, bx = min(int(0.2 * ny), 64), min(int(0.2 * nx), 64)
    region = volume[zidx.to(volume.device)][:, by:ny - by, bx:nx - bx].float()
    center = float(region.mean())
    if method == "global_std":
        scale = float(region.std(unbiased=False))
    else:
        flat = region.flatten()
        scale = float(1.4826 * (flat - flat.median()).abs().median())
    return center, scale + 1e-7


class Normalizer:
    """Applies a model's input normalization to windows, from statistics taken once per volume."""

    def __init__(self, method: Optional[str], volume: torch.Tensor):
        self.method = method or "none"
        self.per_slice = None
        if self.method in ("global_mad", "global_std"):
            self.center, self.scale = global_stats(volume, self.method)
        elif self.method == "slice":  # legacy Ais: every slice standardized on its own
            v = volume.float()
            self.per_slice = (v.mean(dim=(1, 2)), v.std(dim=(1, 2), unbiased=False) + 1e-6)
        elif self.method != "none":
            raise ValueError(f"Unknown normalization {method!r}.")

    def __call__(self, tile: torch.Tensor, z_index: torch.Tensor) -> torch.Tensor:
        if self.method in ("global_mad", "global_std"):
            return (tile - self.center) / self.scale
        if self.per_slice is not None:
            mean, std = (t.to(tile.device)[z_index.to(t.device)] for t in self.per_slice)
            return (tile - mean.view(-1, 1, 1)) / std.view(-1, 1, 1)
        return tile


# ---------------------------------------------------------------------------------------------
# XY resampling for networks that process XY at a coarser pixel size (Ais: Z is not resampled)

def _gaussian_kernel(sigma: float, device) -> torch.Tensor:
    radius = int(4.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _mirror_pad_1d(x: torch.Tensor, r: int, dim: int) -> torch.Tensor:
    """Pad by mirroring about the edge sample (scipy 'mirror'), any pad width."""
    n = x.shape[dim]
    idx = reflect_index(torch.arange(-r, n + r, device=x.device), n)
    return x.index_select(dim, idx)


def downsample_xy(volume: torch.Tensor, out_yx: Tuple[int, int], device, chunk: int = 32) -> torch.Tensor:
    """Resize the XY planes of a (Z, Y, X) volume to ``out_yx``: Gaussian anti-aliasing
    (sigma = (factor - 1) / 2) followed by bilinear interpolation, as scikit-image's
    ``resize(..., anti_aliasing=True)`` does. Computed on ``device`` in Z chunks; returns float32
    on ``volume.device``."""
    nz, ny, nx = volume.shape
    oy, ox = out_yx
    out = torch.empty((nz, oy, ox), dtype=torch.float32, device=volume.device)
    sig = (max(0.0, (ny / oy - 1) / 2), max(0.0, (nx / ox - 1) / 2))
    ky = _gaussian_kernel(sig[0], device) if sig[0] > 0 else None
    kx = _gaussian_kernel(sig[1], device) if sig[1] > 0 else None
    for z0 in range(0, nz, chunk):
        v = volume[z0:z0 + chunk].to(device, dtype=torch.float32)[:, None]  # (c, 1, Y, X)
        if ky is not None:
            r = (ky.numel() - 1) // 2
            v = F.conv2d(_mirror_pad_1d(v, r, 2), ky.view(1, 1, -1, 1))
        if kx is not None:
            r = (kx.numel() - 1) // 2
            v = F.conv2d(_mirror_pad_1d(v, r, 3), kx.view(1, 1, 1, -1))
        v = F.interpolate(v, size=(oy, ox), mode="bilinear", align_corners=False)
        out[z0:z0 + chunk] = v[:, 0].to(out.device)
    return out


def upsample_xy(volume: torch.Tensor, out_yx: Tuple[int, int]) -> torch.Tensor:
    """Bilinear XY resize of a (z, y, x) block with corner-aligned grids (as scipy's zoom, which
    Ais uses to bring its predictions back to the tomogram's size)."""
    return F.interpolate(volume[:, None].float(), size=tuple(out_yx), mode="bilinear", align_corners=True)[:, 0]


# ---------------------------------------------------------------------------------------------
# Window planning

def reflect_index(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Map indices outside [0, n) back inside by mirroring about the edge samples (numpy 'reflect')."""
    if n <= 1:
        return torch.zeros_like(idx)
    period = 2 * (n - 1)
    m = torch.remainder(idx, period)
    return torch.where(m >= n, period - m, m)


class _Axis:
    def __init__(self, n: int, roi_max: int, lo: int, hi: int, multiple: int, fixed: bool, pad: str):
        self.n, self.lo, self.hi, self.pad = n, lo, hi, pad
        multiple = max(1, int(multiple))
        if fixed:
            roi = roi_max
            core = roi - lo - hi
            if core < 1:
                raise ValueError(f"Window of {roi} with margins {lo}+{hi} leaves no core.")
            count = math.ceil(n / core)
        else:
            core_max = roi_max - lo - hi
            if core_max < 1:
                raise ValueError(f"Window of {roi_max} with margins {lo}+{hi} leaves no core.")
            count = math.ceil(n / core_max)
            core = math.ceil(n / count)  # balance the windows instead of a thin last one
            roi = math.ceil((core + lo + hi) / multiple) * multiple
            core = roi - lo - hi
            count = math.ceil(n / core)  # rounding up to the multiple can make trailing windows redundant
        self.roi, self.core, self.count = roi, core, count
        self.starts = [i * core for i in range(count)]  # core start in volume coordinates

    def index(self, start: int, device) -> torch.Tensor:
        """Source indices of the window whose core starts at ``start``."""
        idx = torch.arange(start - self.lo, start - self.lo + self.roi, device=device)
        if self.pad == "edge":
            return idx.clamp(0, self.n - 1)
        return reflect_index(idx, self.n)


class WindowPlan:
    def __init__(self, shape: Sequence[int], window: Dict, roi_scale: Sequence[float] = (1, 1, 1)):
        pads = window.get("pad", ["reflect"] * 3)
        self.axes = []
        for d in range(3):
            roi = int(window["roi"][d])
            if not window["fixed"][d]:
                roi = max(int(roi * roi_scale[d]), window["margin_lo"][d] + window["margin_hi"][d] + 1)
            self.axes.append(_Axis(int(shape[d]), roi, int(window["margin_lo"][d]), int(window["margin_hi"][d]),
                                   int(window["multiple"][d]), bool(window["fixed"][d]), pads[d]))

    @property
    def roi(self) -> Tuple[int, int, int]:
        return tuple(a.roi for a in self.axes)

    def windows(self):
        az, ay, ax = self.axes
        for z in az.starts:
            for y in ay.starts:
                for x in ax.starts:
                    yield z, y, x

    def __len__(self):
        return self.axes[0].count * self.axes[1].count * self.axes[2].count


# ---------------------------------------------------------------------------------------------

_PEAK = {}  # device -> highest torch.cuda.max_memory_allocated seen before a peak-stats reset


def reset_peak_memory(device) -> None:
    """Reset CUDA peak-memory stats, remembering the peak so far for :func:`peak_memory_allocated`."""
    device = torch.device(device)
    _PEAK[device] = max(_PEAK.get(device, 0), torch.cuda.max_memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)


def peak_memory_allocated(device) -> int:
    """Peak bytes allocated by PyTorch on ``device`` over the whole process, across resets."""
    device = torch.device(device)
    return max(_PEAK.get(device, 0), torch.cuda.max_memory_allocated(device))


def is_cuda_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(e).lower()


def inference_autocast(device: torch.device):
    """fp16 autocast on GPUs with fast fp16 (Volta and newer), else full precision.

    Follows ``train_helper.auto_amp``'s decision on whether mixed precision is worth it on this
    GPU, but uses fp16 rather than bf16 for inference: its 10-bit mantissa keeps outputs closer to
    the float32 originals, and these networks' normalized activations are far from fp16's range
    limits.
    """
    from octopi.pytorch.train_helper import auto_amp

    enabled, _, _ = auto_amp(device)
    if not enabled:
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16)


class TiledRunner:
    """Runs one network over a (Z, Y, X) volume window by window (see module docstring)."""

    def __init__(self, model, window: Dict, device: torch.device, batch_size: int, tta: List[Tuple[Callable, Callable]]):
        self.model = model
        self.window = window
        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self._roi = None
        self.tta = tta
        self.roi_scale = [1.0, 1.0, 1.0]
        self._sized = False  # batch size not yet fitted to the measured memory of one window
        self._plan_roi = None  # window size of the plan whose cores have been sent to the sink
        self._next = 0  # index (in plan order) of the first window whose core is not yet sunk

    def _shrink(self) -> bool:
        """Lower memory use after an out-of-memory error. Returns False when nothing is left to lower."""
        if self.batch_size > 1:
            self.batch_size //= 2
            print(f"[INFO] CUDA out of memory: lowering the window batch size to {self.batch_size}.")
            return True
        net = self.model
        if getattr(net, "slices_per_call", 1) > 1:
            net.slices_per_call = max(1, net.slices_per_call // 2)
            print(f"[INFO] CUDA out of memory: lowering slices per call to {net.slices_per_call}.")
            return True
        flexible = [d for d in range(3) if not self.window["fixed"][d]]
        before = [int(self.window["roi"][d] * self.roi_scale[d]) for d in flexible]
        for d in flexible:
            m = self.window["margin_lo"][d] + self.window["margin_hi"][d]
            if self.window["roi"][d] * self.roi_scale[d] * 0.75 > m + self.window["multiple"][d]:
                self.roi_scale[d] *= 0.75
        after = [int(self.window["roi"][d] * self.roi_scale[d]) for d in flexible]
        if after != before:
            print(f"[INFO] CUDA out of memory: shrinking the window to {after} (axes {flexible}).")
            return True
        return False

    def run(self, volume: torch.Tensor, normalizer: Normalizer, sink: Callable,
            reset: Optional[Callable[[], None]] = None) -> None:
        """Call ``sink(z0, y0, x0, prob)`` with the TTA-averaged foreground probability of every
        window core (float32, on the compute device; cores at the far edge are cropped to the volume).

        Each core reaches the sink once: after a CUDA out-of-memory error the run resumes at the
        first core not yet sunk. The exception is an error that forces a smaller window, whose cores
        no longer line up with the old ones: the run then starts over, calling ``reset()`` first to
        undo what the sink received. Without ``reset``, the sink must tolerate cores sent again
        (e.g. by overwriting)."""
        benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True  # windows share one shape: let cuDNN pick its fastest kernels
        try:
            self._run_with_retries(volume, normalizer, sink, reset)
        finally:
            torch.backends.cudnn.benchmark = benchmark

    def _fit_batch_size(self, peak_one: int, baseline: int) -> None:
        """Largest batch (<= the requested one) whose estimated peak fits in 85% of free memory."""
        self._sized = True
        if self.batch_size <= 1:
            return
        per_window = max(1, peak_one - baseline)
        free, _ = torch.cuda.mem_get_info(self.device)
        fit = int((0.85 * free + torch.cuda.memory_reserved(self.device) - baseline) // per_window)
        fit = max(1, min(self.batch_size, fit))
        print(f"[INFO] One window {self._roi} takes {per_window / 1024**3:.2f} GB of GPU memory: "
              f"running {fit} window(s) at a time (requested {self.batch_size}).")
        self.batch_size = fit

    def _is_oom(self, e: BaseException) -> bool:
        return self.device.type == "cuda" and is_cuda_oom(e)

    def _run_with_retries(self, volume, normalizer, sink, reset):
        while True:
            try:
                return self._run(volume, normalizer, sink, reset)
            except BaseException as e:  # noqa: B036 - re-raised below unless it is a CUDA OOM
                if not self._is_oom(e):
                    raise
                torch.cuda.empty_cache()
                if not self._shrink():
                    raise RuntimeError(
                        "CUDA out of memory even with one window, one slice per call and the smallest "
                        "window. Free GPU memory (other processes?) or run on a larger GPU."
                    ) from e

    def _run(self, volume, normalizer, sink, reset):
        plan = WindowPlan(volume.shape, self.window, self.roi_scale)
        self._roi = plan.roi
        if plan.roi != self._plan_roi:
            # new window size: cores already sunk belong to the old plan, so start over
            if self._next > 0 and reset is not None:
                reset()
            self._plan_roi, self._next = plan.roi, 0
        az, ay, ax = plan.axes
        src = volume.device
        jobs = list(plan.windows())
        # Run the first two windows alone and measure the second: the first one also pays for cuDNN's
        # kernel search (benchmark mode), whose scratch memory would inflate the estimate.
        alone = 2 if self.device.type == "cuda" and not self._sized and len(jobs) > 1 else 0
        with torch.inference_mode(), inference_autocast(self.device):
            b0 = self._next  # resume after an out-of-memory error with the same plan
            while b0 < len(jobs):
                measure = alone == 1
                if measure:
                    torch.cuda.synchronize(self.device)
                    baseline = torch.cuda.memory_allocated(self.device)
                    reset_peak_memory(self.device)
                n = 1 if alone else self.batch_size
                batch = jobs[b0:b0 + n]
                b0 += len(batch)
                tiles, zidx = [], []
                for z, y, x in batch:
                    iz, iy, ix = az.index(z, src), ay.index(y, src), ax.index(x, src)
                    t = volume.index_select(0, iz).index_select(1, iy).index_select(2, ix)
                    t = t.to(self.device, dtype=torch.float32, non_blocking=True)
                    tiles.append(normalizer(t, iz))
                x_in = torch.stack(tiles)[:, None]  # (B, 1, Z, Y, X)
                acc = None
                for fwd, inv in self.tta:
                    p = torch.sigmoid(self.model.foreground_logit(fwd(x_in)).float())
                    p = inv(p)
                    acc = p if acc is None else acc.add_(p)
                acc /= len(self.tta)
                for i, (z, y, x) in enumerate(batch):
                    cz = min(az.core, az.n - z)
                    cy = min(ay.core, ay.n - y)
                    cx = min(ax.core, ax.n - x)
                    core = acc[i, 0, az.lo:az.lo + cz, ay.lo:ay.lo + cy, ax.lo:ax.lo + cx]
                    sink(z, y, x, core)
                    self._next += 1
                del x_in, acc, tiles
                if measure:
                    self._fit_batch_size(torch.cuda.max_memory_allocated(self.device), baseline)
                alone = max(0, alone - 1)


class LabelMerger:
    """Incremental multi-label merge by list order: a voxel takes the label of the first model (in
    the order the models are merged) that claims it; a voxel no model claims stays background (0).

    Priority by order, rather than by highest probability, keeps thin structures listed first (e.g.
    membranes) from being absorbed by large compartments whose interior probability is near 1.
    Holds only the uint8 label map, so memory does not grow with the number of models.
    """

    def __init__(self, shape, device):
        self.labels = torch.zeros(tuple(shape), dtype=torch.uint8, device=device)

    def update(self, region, claim: torch.Tensor, label) -> None:
        """``claim`` (bool) covers ``region`` (a tuple of slices); ``label`` is an int or a uint8
        tensor of the same shape. Only voxels not claimed by an earlier model are written."""
        current = self.labels[region]
        take = claim.to(current.device, non_blocking=True) & (current == 0)
        if torch.is_tensor(label):
            label = label.to(current.device, dtype=torch.uint8)
        self.labels[region] = torch.where(take, label, current)

    def update_binary(self, region, prob: torch.Tensor, label: int) -> None:
        self.update(region, prob > 0.5, label)

    def revert(self, label: int) -> None:
        """Undo every claim of ``label``. Each label group owns its labels, so this restores the
        map to its state before that group ran (used when a tiled run restarts after an OOM)."""
        self.labels[self.labels == label] = 0
