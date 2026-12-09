"""Slab inference for easymode's Ais 3D networks (``ezm-3d``: 16-slice slabs in, 16 slices out).

Reproduces what Ais's command-line segmentation (ais-cryoet 1.2.43) does with these models, so a
converted network gives the same probabilities as in easymode:

  * global_mad normalization of the native volume. The networks use BatchNorm with frozen
    statistics, so unlike octopi's own models they do not absorb the input scale.
  * XY-only rescale to the model's pixel size (anti-aliased); Z is never rescaled. The result is
    interpolated back to the input's XY shape.
  * XY reflect padding to a multiple of 32 plus 64, then XY tiles whose ``border`` pixels per side
    are discarded. Tiles step by ``tile - 2 * border``, so their centres partition the plane and
    every voxel comes from exactly one tile.
  * Slabs step by ``stride`` slices in Z and each keeps only its central ``stride`` output slices
    (so again every slice comes from one slab); slabs reaching past the volume's ends are filled
    by reflection.
  * Test-time augmentation over Ais's 8 XY rotations/flips, averaged, clipped to [0, 1].

Unlike Ais, tiles run in batches (the result is identical), and the full-volume arrays stay on
the CPU while the tiles run on the model's device.

Arrays are (Z, Y, X). The network takes (B, 1, Y, X, Z) (Keras axis order, see keras_graph).
"""
import math

import numpy as np
import torch

TILE = 512      # XY tile; the encoder halves XY four times, so it must be a multiple of 32
BORDER = 64     # discarded border per tile side
_CONTEXT = 64   # minimum reflect context around the plane, so edge voxels sit in a tile centre

# (rot90 count in the XY plane, flip X) for each TTA pass, in Ais's order
_TTA = [(0, False), (1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True)]
MAX_TTA = len(_TTA)


def global_mad_normalize(volume: np.ndarray, n_slices: int = 32) -> np.ndarray:
    """Centre on the mean and scale by 1.4826 * MAD, both measured on up to ``n_slices`` evenly
    spaced Z slices, inside an XY margin of 20% (at most 64 px) per side."""
    nz, ny, nx = volume.shape
    z = np.linspace(0, nz - 1, min(n_slices, nz)).astype(int)
    my, mx = min(int(0.2 * ny), 64), min(int(0.2 * nx), 64)
    region = np.asarray(volume[z, my:ny - my, mx:nx - mx], dtype=np.float32)
    center = float(np.mean(region))
    scale = 1.4826 * float(np.median(np.abs(region - np.median(region)))) + 1e-7
    out = np.array(volume, dtype=np.float32)
    out -= center
    out /= scale
    return out


def slab_stride(depth: int, z_jitter: int) -> int:
    """Number of central slices kept from each slab. Half the slab, unless the network was trained
    with a smaller Z jitter: it only learned to predict slices within z_jitter // 2 of the centre."""
    half_jitter = z_jitter // 2
    kept = min(depth // 2, 2 * half_jitter) if half_jitter else depth // 2
    return max(kept, 1)


def _tile_padding(n: int, tile: int, border: int):
    """(before, after) reflect padding of an axis of length ``n``: at least ``_CONTEXT`` in front,
    and enough behind for a whole number of tiles, whose centres then cover the axis exactly."""
    step, before = tile - 2 * border, max(_CONTEXT, border)
    extra_tiles = max(0, math.ceil((n + 2 * before - tile) / step))
    return before, tile + extra_tiles * step - n - before


@torch.inference_mode()
def _predict_slabs(model, volume, depth, stride, tile, border, batch_size, device):
    """Probabilities for every voxel of ``volume`` (Z, Y, X), one network pass per (slab, tile)."""
    nz, ny, nx = volume.shape
    lead = (depth - stride) // 2   # index, within a slab, of the first slice it keeps
    pad_y, pad_x = _tile_padding(ny, tile, border), _tile_padding(nx, tile, border)
    py, px = pad_y[0], pad_x[0]
    step = tile - 2 * border
    tiles = [(y0, x0) for y0 in range(0, ny + sum(pad_y) - tile + 1, step)
             for x0 in range(0, nx + sum(pad_x) - tile + 1, step)]
    jobs = [(z0, y0, x0) for z0 in range(-lead, nz - lead, stride) for y0, x0 in tiles]

    # slabs reaching past the volume's ends read mirrored slices: z_index[z + depth] is slice z
    z_index = np.pad(np.arange(nz), depth, mode="reflect")
    out = np.zeros((nz, ny, nx), dtype=np.float32)
    slab_z0, slab = None, None
    for b in range(0, len(jobs), batch_size):
        batch = jobs[b:b + batch_size]
        inputs = []
        for z0, y0, x0 in batch:
            if z0 != slab_z0:   # jobs are slab-major: pad each slab once
                slab_z0 = z0
                slab = np.pad(volume[z_index[z0 + depth:z0 + 2 * depth]], ((0, 0), pad_y, pad_x), mode="reflect")
            inputs.append(slab[:, y0:y0 + tile, x0:x0 + tile])
        x = torch.from_numpy(np.stack(inputs).transpose(0, 2, 3, 1)[:, None].astype(np.float32))
        pred = model(x.to(device))[:, 0].float().cpu().numpy()   # (B, Y, X, Z)

        for (z0, y0, x0), p in zip(batch, pred):
            # the tile's centre, clipped to the real volume (the padding is discarded)
            za, ya, xa = z0 + lead, y0 + border - py, x0 + border - px
            z1, y1, x1 = min(za + stride, nz), min(ya + step, ny), min(xa + step, nx)
            z_, y_, x_ = max(za, 0), max(ya, 0), max(xa, 0)
            if y_ >= y1 or x_ >= x1:
                continue
            out[z_:z1, y_:y1, x_:x1] = p[y_ - y0 + py:y1 - y0 + py,
                                         x_ - x0 + px:x1 - x0 + px,
                                         z_ - z0:z1 - z0].transpose(2, 0, 1)
    return out


def predict_slab_3d(model, volume, voxel_size: float, model_apix: float, depth: int, z_jitter: int,
                    ntta: int = 1, batch_size: int = 1, tile: int = TILE, border: int = BORDER) -> np.ndarray:
    """Foreground probability (float32, same shape as ``volume``) from an Ais slab network.

    Args:
        model: Network mapping (B, 1, Y, X, depth) to sigmoid probabilities of the same shape.
        volume: Tomogram (Z, Y, X) at ``voxel_size`` Å/px. Any affine intensity scaling is fine:
            it is undone by the global_mad normalization.
        voxel_size: Pixel size of ``volume`` in Å.
        model_apix: XY pixel size the network works at (Ais metadata ``apix``).
        depth, z_jitter: Ais metadata ``model_depth`` and ``z_jitter``.
        ntta: Number of XY rotation/flip passes to average (1-8).
        batch_size: Tiles per network pass.
    """
    from scipy.ndimage import zoom
    from skimage.transform import resize

    if tile % 32 or not 0 <= border <= tile // 3:
        raise ValueError(f"tile must be a multiple of 32 and border at most tile // 3 (got {tile}, {border}).")
    if not 1 <= ntta <= MAX_TTA:
        raise ValueError(f"ntta must be between 1 and {MAX_TTA}, got {ntta}.")
    device = next(model.parameters()).device

    volume = global_mad_normalize(np.asarray(volume))
    nz, ny, nx = volume.shape
    scale = float(voxel_size) / float(model_apix)
    rescale = abs(1.0 - scale) >= 0.05   # Ais leaves near-matching pixel sizes alone
    if rescale:
        volume = resize(volume, (nz, round(ny * scale), round(nx * scale)), anti_aliasing=True)

    # Ais pads before the TTA rotations, and once more per tile, both by reflection
    _, sy, sx = volume.shape
    pad_y, pad_x = -sy % 32 + 64, -sx % 32 + 64
    y0, x0 = pad_y // 2, pad_x // 2
    volume = np.pad(volume, ((0, 0), (y0, pad_y - y0), (x0, pad_x - x0)), mode="reflect")

    stride = slab_stride(depth, z_jitter)
    seg = np.zeros((nz, sy, sx), dtype=np.float32)
    for k, flip in _TTA[:ntta]:
        v = np.rot90(volume, k, axes=(1, 2))
        if flip:
            v = v[:, :, ::-1]
        p = _predict_slabs(model, v, depth, stride, tile, border, batch_size, device)
        if flip:
            p = p[:, :, ::-1]
        seg += np.rot90(p, -k, axes=(1, 2))[:, y0:y0 + sy, x0:x0 + sx]
    seg = np.clip(seg / ntta, 0.0, 1.0)

    if rescale:
        seg = zoom(seg, (1.0, ny / sy, nx / sx), order=1, prefilter=False)
    return seg
