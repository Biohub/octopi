"""Shared helpers for turning segmentation volumes into particle coordinates."""
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple
import re

from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import scipy.ndimage as ndi
import numpy as np

# torch is imported inside the GPU helpers so that this module stays light on CPU

MAX_CAP = 255  # largest distance (voxels) whose square fits uint16
_FAR = 1 << 24  # squared distance standing in for "no background within reach"


def stage_timer(
    timings: Optional[Dict[str, float]], sync: Optional[Callable[[], None]] = None
) -> Callable[[str], None]:
    """
    Return ``mark(stage)``, which adds the seconds since the previous mark to ``timings[stage]``.
    With ``timings=None`` the returned function does nothing. ``sync`` is called before each
    reading of the clock, to wait for queued GPU work.
    """
    if timings is None:
        return lambda stage: None

    last = perf_counter()

    def mark(stage: str) -> None:
        nonlocal last
        if sync is not None:
            sync()
        now = perf_counter()
        timings[stage] = timings.get(stage, 0.0) + now - last
        last = now

    return mark


def count(counters: Optional[Dict[str, int]], key: str) -> None:
    """Add one to ``counters[key]``; does nothing with ``counters=None``."""
    if counters is not None:
        counters[key] = counters.get(key, 0) + 1


def crop_label_mask(
    segmentation: np.ndarray, label: int
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int]]]:
    """
    Boolean mask of ``label`` cropped to its bounding box.

    Returns:
        (mask, (z0, y0, x0)): Contiguous crop and its offset in ``segmentation``,
            or None if the label is absent.
    """
    # find_objects avoids np.where's index arrays
    mask = (segmentation == label)
    slices = ndi.find_objects(mask.view(np.uint8))
    if not slices or slices[0] is None:
        return None
    sl = slices[0]
    # copy so the full-volume mask can be freed
    return mask[sl].copy(), (sl[0].start, sl[1].start, sl[2].start)


def basin_sizes_and_centroids(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Voxel count and centroid of every label in a 3D integer volume (0 is background).

    Returns:
        sizes (np.ndarray): Shape (N,), where entry ``i`` describes label ``i + 1``.
        centroids (np.ndarray): Shape (N, 3) in [Z, Y, X]; NaN for unused labels.
    """
    coords = np.nonzero(labels)
    values = labels[coords]
    sizes = np.bincount(values)[1:]
    sums = [np.bincount(values, weights=axis)[1:] for axis in coords]
    with np.errstate(invalid='ignore'):
        centroids = np.stack(sums, axis=1) / sizes[:, None]
    return sizes, centroids


def remove_repeated_picks(coordinates: np.ndarray,
                               distance_threshold: float) -> np.ndarray:
    if coordinates is None or len(coordinates) == 0:
        return coordinates
    if len(coordinates) == 1:
        return coordinates.copy()

    pts = coordinates[:, :3]
    tree = cKDTree(pts)
    # Sparse neighbor graph: edges between points within threshold
    pairs = tree.sparse_distance_matrix(tree, distance_threshold, output_type='coo_matrix')
    n = len(coordinates)
    # Make it symmetric and include self-loops
    A = coo_matrix((np.ones_like(pairs.data), (pairs.row, pairs.col)), shape=(n, n))
    A = A.maximum(A.T)  # undirected
    A.setdiag(1)

    n_comp, labels = connected_components(A, directed=False)
    out = np.vstack([coordinates[labels == k].mean(axis=0) for k in range(n_comp)])
    return out


############################# GPU HELPERS (PYTORCH) #########################


def resolve_device(device: str = 'auto') -> str:
    """
    Turn ``'auto'``, ``'cpu'``, ``'cuda'`` or ``'cuda:N'`` into the device to use.
    ``'auto'`` is CUDA if available, else CPU. An unavailable CUDA device is an error.
    """
    if device == 'cpu':
        return device
    if device != 'auto' and not re.fullmatch(r'cuda(:\d+)?', device):
        raise ValueError(f"Invalid device '{device}'. Expected 'auto', 'cpu', 'cuda' or 'cuda:N'.")

    import torch
    n_devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if device == 'auto':
        return 'cuda' if n_devices else 'cpu'
    index = int(device.partition(':')[2] or 0)
    if index >= n_devices:
        raise ValueError(f"Device '{device}' requested, but {n_devices} CUDA device(s) are available.")
    return device


def select_gpus(device: str = 'auto') -> List[str]:
    """Every visible GPU for ``'auto'``, the given one for ``'cuda[:N]'``, none for ``'cpu'``."""
    resolved = resolve_device(device)
    if resolved == 'cpu':
        return []
    import torch
    if device == 'auto':
        return [f'cuda:{i}' for i in range(torch.cuda.device_count())]
    return ['cuda:0' if resolved == 'cuda' else resolved]


def free_gpu_memory(device: str) -> int:
    """Bytes that new processes can use on a GPU; 0 if it cannot even hold a CUDA context."""
    import torch
    try:
        return torch.cuda.mem_get_info(device)[0]
    except RuntimeError as e:
        if not is_out_of_memory(e):
            raise
        return 0


def is_out_of_memory(error: BaseException) -> bool:
    """True for allocator errors and for a CUDA context that does not fit on the device."""
    import torch
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and 'out of memory' in str(error).lower())


def upload_itemsize(dtype: np.dtype) -> int:
    """Bytes per voxel of a label volume after ``upload_segmentation``."""
    return 8 if dtype.kind == 'u' and dtype.itemsize > 1 else dtype.itemsize


def upload_segmentation(segmentation, device):
    """Copy a label volume to a torch device; a tensor already there is returned as is."""
    import torch
    if isinstance(segmentation, np.ndarray):
        if upload_itemsize(segmentation.dtype) != segmentation.dtype.itemsize:
            segmentation = segmentation.astype(np.int64)  # torch barely supports wide unsigned types
        segmentation = torch.from_numpy(np.ascontiguousarray(segmentation))
    return segmentation.to(device)


def crop_label_mask_torch(segmentation, label: int):
    """Torch version of ``crop_label_mask``."""
    mask = (segmentation == label)
    plane = mask.any(dim=0)
    profiles = (mask.any(dim=2).any(dim=1), plane.any(dim=1), plane.any(dim=0))
    bounds = []
    for profile in profiles:
        index = profile.nonzero()
        if not len(index):
            return None
        bounds.append((int(index[0]), int(index[-1]) + 1))
    # clone so the full-volume mask can be freed
    crop = mask[tuple(slice(*b) for b in bounds)].clone()
    return crop, tuple(b[0] for b in bounds)


def binary_opening_torch(mask):
    """6-connected opening, equal to ``ndi.binary_opening`` (outside the array is background)."""
    eroded = mask.clone()
    for axis, n in enumerate(mask.shape):
        eroded.narrow(axis, 1, n - 1).logical_and_(mask.narrow(axis, 0, n - 1))
        eroded.narrow(axis, 0, n - 1).logical_and_(mask.narrow(axis, 1, n - 1))
        eroded.select(axis, 0).fill_(False)
        eroded.select(axis, n - 1).fill_(False)
    opened = eroded.clone()
    for axis, n in enumerate(mask.shape):
        opened.narrow(axis, 1, n - 1).logical_or_(eroded.narrow(axis, 0, n - 1))
        opened.narrow(axis, 0, n - 1).logical_or_(eroded.narrow(axis, 1, n - 1))
    return opened


def squared_distance_torch(mask, cap: int):
    """
    Integer squared distance from each voxel of ``mask`` to the nearest background voxel,
    searching up to ``cap`` voxels along each axis.

    A background voxel at distance <= cap is within cap along every axis, so it is always
    found: values <= cap**2 are exact, and a larger value means the true distance exceeds cap.

    Returns:
        (d2, reached): int32 tensor, and whether any foreground voxel lies beyond the cap.
    """
    import torch
    # Up to cap 127, "far" + cap**2 fits int16, which halves the memory the passes move. Anything
    # above cap**2 only means "beyond the cap", so the smaller stand-in gives the same answer.
    small = cap <= 127
    far = cap * cap + 1 if small else _FAR
    d2 = mask.to(torch.int16 if small else torch.int32) * far
    for axis, n in enumerate(mask.shape):
        out = d2.clone()
        for k in range(1, min(cap, n - 1) + 1):
            low, high = d2.narrow(axis, 0, n - k), d2.narrow(axis, k, n - k)
            for target, source in ((out.narrow(axis, k, n - k), low), (out.narrow(axis, 0, n - k), high)):
                torch.minimum(target, source + k * k, out=target)
        d2 = out
    return d2, bool(d2.max() > cap * cap)


def search_caps(max_radius: float) -> List[int]:
    """Search caps to try in turn: ``ceil(max_radius) + 2``, then doubled up to 4x that."""
    caps = [int(min(np.ceil(max_radius) + 2, MAX_CAP))]  # max_radius may be inf (no upper size bound)
    limit = min(4 * caps[0], MAX_CAP)
    while caps[-1] < limit:
        caps.append(min(2 * caps[-1], limit))
    return caps


def distance_and_maxima_torch(mask, cap: int, filter_size: int, slabs: List[Tuple[int, int]]):
    """
    Squared distance to the background and local maxima of ``mask``, one slab at a time.

    Args:
        mask (torch.Tensor): 3D boolean mask.
        cap (int): Search cap of the distance transform, in voxels.
        filter_size (int): Window of the max filter.
        slabs (list): (start, stop) of each slab along the longest axis. The result does not
            depend on them, because every slab is computed with a halo.

    Returns:
        (d2, local_max): uint16 and boolean arrays, or None if a distance exceeds the cap.
    """
    import torch
    axis = int(np.argmax(mask.shape))
    # A maximum depends on distances up to half a window away, and those on voxels within the
    # cap. A distance beyond the cap in the halo is in the core of another slab, and found there.
    halo = cap + filter_size // 2
    d2_host = np.empty(tuple(mask.shape), dtype=np.uint16)
    max_host = np.empty(tuple(mask.shape), dtype=bool)

    for start, stop in slabs:
        low, high = max(start - halo, 0), min(stop + halo, mask.shape[axis])
        core = (axis, start - low, stop - start)

        def to_host(tensor, array):
            torch.from_numpy(array).narrow(axis, start, stop - start).copy_(tensor)

        slab = mask.narrow(axis, low, high - low)
        d2, reached = squared_distance_torch(slab, cap)
        if reached and bool(d2.narrow(*core).max() > cap * cap):
            return None
        to_host(d2.narrow(*core).to(torch.uint16), d2_host)

        # squared distances are monotonic in distance, so they have the same local maxima
        heights = d2.to(torch.float32)  # exact: at most _FAR = 2**24
        del d2
        local_max = (heights == maximum_filter_torch(heights, filter_size))
        del heights
        local_max &= slab
        to_host(local_max.narrow(*core).contiguous(), max_host)
        del local_max
    return d2_host, max_host


def maximum_filter_torch(volume, size: int):
    """Equal to ``ndi.maximum_filter(volume, size=size)`` for a float volume, also for even sizes."""
    import torch.nn.functional as F
    # scipy's window covers offsets -(size // 2) .. size - size // 2 - 1. Its 'reflect' border
    # only repeats values already inside the window, so padding with -inf gives the same maximum.
    before, after = size // 2, size - size // 2 - 1
    out = volume[None, None]
    for axis in range(3):
        padding, kernel = [0] * 6, [1, 1, 1]
        padding[2 * (2 - axis):2 * (2 - axis) + 2] = before, after  # F.pad lists the last axis first
        kernel[axis] = size
        out = F.max_pool3d(F.pad(out, padding, value=float('-inf')), kernel, stride=1)
    return out[0, 0]
