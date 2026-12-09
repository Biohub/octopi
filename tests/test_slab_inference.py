"""Tests for octopi.pytorch.slab_inference (easymode / Ais 3D slab networks), on CPU.

Parity with Ais itself (TensorFlow, real weights) is checked separately by a scratch harness
(notes/easymode_parity); these tests pin down the tiling and stitching with fake networks.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.transforms import NormalizeIntensity
from scipy.ndimage import zoom
from skimage.transform import resize

from octopi.pytorch import slab_inference as si


class Identity(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))   # predict_slab_3d reads the device from here

    def forward(self, x):
        return x.clone()


class Position(Identity):
    """Outputs each voxel's index along one axis of the (B, 1, Y, X, Z) tile."""

    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        shape = [1] * 5
        shape[self.axis] = x.shape[self.axis]
        return torch.arange(x.shape[self.axis], dtype=x.dtype).reshape(shape).expand_as(x).clone()


class BoxFilter(Identity):
    """3x3x3 mean with zero padding: its tile results only match a whole-volume filter if every
    voxel sees the right neighbours, including reflected ones past the volume's ends."""

    def forward(self, x):
        return F.conv3d(x, torch.full((1, 1, 3, 3, 3), 1 / 27, dtype=x.dtype), padding=1)


def _volume(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape).astype(np.float32)


def _slabs(model, vol, depth=16, stride=8, tile=64, border=16, batch_size=3):
    return si._predict_slabs(model, vol, depth, stride, tile, border, batch_size, torch.device("cpu"))


def test_slab_stride():
    assert si.slab_stride(16, 8) == 8    # easymode's sv2-3d networks
    assert si.slab_stride(16, 4) == 4    # capped by the supervised range
    assert si.slab_stride(16, 0) == 8    # no jitter: half the depth
    assert si.slab_stride(1, 0) == 1


@pytest.mark.parametrize("shape, tile, border", [
    ((40, 130, 70), 64, 16),     # several tiles in Y and X, odd sizes
    ((5, 37, 50), 64, 16),       # fewer slices than one slab: Z filled by reflection
    ((19, 20, 33), 512, 64),     # much smaller than one (default) tile
    ((1, 32, 32), 96, 32),
])
def test_identity_is_exact(shape, tile, border):
    vol = _volume(shape)
    assert np.array_equal(_slabs(Identity(), vol, tile=tile, border=border), vol)


def test_each_slice_comes_from_a_slab_centre():
    nz, depth, stride = 37, 16, 8
    out = _slabs(Position(axis=4), _volume((nz, 70, 70)), depth=depth, stride=stride)
    lead = (depth - stride) // 2
    expected = lead + np.arange(nz) % stride
    assert np.array_equal(out[:, 0, 0], expected)
    assert (out == expected[:, None, None]).all()


@pytest.mark.parametrize("axis", [2, 3])
def test_each_pixel_comes_from_a_tile_centre(axis):
    tile, border = 64, 16
    out = _slabs(Position(axis=axis), _volume((9, 150, 130)), tile=tile, border=border)
    assert out.min() >= border and out.max() < tile - border


def test_tiles_see_reflected_context():
    vol = _volume((21, 150, 90))
    out = _slabs(BoxFilter(), vol)
    padded = torch.from_numpy(np.pad(vol, 1, mode="reflect"))[None, None]
    expected = F.conv3d(padded, torch.full((1, 1, 3, 3, 3), 1 / 27)).numpy()[0, 0]
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_batch_size_does_not_change_the_result():
    vol = _volume((30, 100, 80))
    ref = _slabs(BoxFilter(), vol, batch_size=1)
    assert np.array_equal(_slabs(BoxFilter(), vol, batch_size=7), ref)


@pytest.mark.parametrize("ntta", [1, 3, 8])
def test_tta_identity(ntta):
    vol = _volume((20, 45, 61))   # non-square, so the 90 degree rotations swap Y and X
    out = si.predict_slab_3d(Identity(), vol, 10.0, 10.0, 16, 8, ntta=ntta, tile=64, border=16)
    np.testing.assert_allclose(out, np.clip(si.global_mad_normalize(vol), 0, 1), atol=1e-6)


def test_rescales_xy_only():
    vol = _volume((12, 81, 64))
    out = si.predict_slab_3d(Identity(), vol, 10.0, 20.0, 16, 8, tile=64, border=16)
    assert out.shape == vol.shape
    small = resize(si.global_mad_normalize(vol), (12, 40, 32), anti_aliasing=True)   # round(40.5) = 40
    expected = zoom(np.clip(small, 0, 1).astype(np.float32), (1, 81 / 40, 64 / 32), order=1, prefilter=False)
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_near_matching_pixel_size_is_not_rescaled():
    vol = _volume((12, 50, 50))
    out = si.predict_slab_3d(Identity(), vol, 10.4, 10.0, 16, 8, tile=64, border=16)
    np.testing.assert_allclose(out, np.clip(si.global_mad_normalize(vol), 0, 1), atol=1e-6)


def test_global_mad_is_affine_invariant():
    """octopi's loader has already mean/std-normalized the tomogram; global_mad undoes that."""
    rng = np.random.default_rng(3)
    vol = (rng.gamma(2.0, 1.0, (40, 200, 180)) * 37.0 + 1200.0).astype(np.float32)   # skewed, offset
    ref = si.global_mad_normalize(vol)
    loader = NormalizeIntensity()(torch.from_numpy(vol)).numpy()
    np.testing.assert_allclose(si.global_mad_normalize(loader), ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(si.global_mad_normalize(vol * -0.01 - 3.0), -ref, rtol=1e-4, atol=1e-4)


def test_global_mad_statistics():
    vol = _volume((50, 300, 100))
    z = np.linspace(0, 49, 32).astype(int)
    region = vol[z, 60:240, 20:80]   # margins: min(20%, 64) per side
    mad = 1.4826 * np.median(np.abs(region - np.median(region)))
    np.testing.assert_allclose(si.global_mad_normalize(vol), (vol - region.mean()) / mad, rtol=1e-5, atol=1e-5)


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        si.predict_slab_3d(Identity(), _volume((4, 8, 8)), 10, 10, 16, 8, ntta=9)
    with pytest.raises(ValueError):
        si.predict_slab_3d(Identity(), _volume((4, 8, 8)), 10, 10, 16, 8, tile=100)
