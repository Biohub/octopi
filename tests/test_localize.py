"""Tests for watershed localization on small synthetic label volumes."""
import numpy as np
import pytest
import scipy.ndimage as ndi
from skimage.segmentation import watershed

from octopi.extract import helpers, localize

SHAPE = (40, 56, 56)
STAGES = {"crop", "opening", "edt", "max_filter", "watershed", "centroids"}

# name -> list of (center, radius)
CASES = {
    "single": [((20, 25, 30), 5)],
    "isolated": [((10, 10, 10), 5), ((10, 40, 12), 5), ((28, 26, 40), 6)],
    "touching": [((20, 20, 15), 5), ((20, 20, 26), 5)],
    "overlapping": [((20, 20, 15), 6), ((20, 22, 24), 6), ((20, 40, 40), 4)],
    "empty": [],
}


def spheres(particles, label=1, shape=SHAPE):
    seg = np.zeros(shape, dtype=np.uint8)
    grid = np.indices(shape)
    for center, radius in particles:
        offset = grid - np.reshape(center, (3, 1, 1, 1))
        seg[(offset ** 2).sum(axis=0) <= radius ** 2] = label
    return seg


def reference_watershed(segmentation, label, filter_size, min_radius, max_radius):
    """The implementation before the bincount change, which used ndi.center_of_mass."""
    min_sz = localize.FOUR_THIRDS_PI * (min_radius ** 3)
    max_sz = localize.FOUR_THIRDS_PI * (max_radius ** 3)
    mask = (segmentation == label)
    slices = ndi.find_objects(mask.view(np.uint8))
    if not slices or slices[0] is None:
        return []
    sl = slices[0]
    mask_c = mask[sl].copy()
    opened = ndi.binary_opening(mask_c, structure=ndi.generate_binary_structure(3, 1))
    if not opened.any():
        return []
    dist = ndi.distance_transform_edt(opened).astype(np.float32, copy=False)
    local_max = (dist == ndi.maximum_filter(dist, size=filter_size))
    local_max &= opened
    markers, _ = ndi.label(local_max)
    if int(markers.max()) == 0:
        return []
    np.negative(dist, out=dist)
    labels_ws = watershed(dist, markers=markers, mask=opened)
    n_labels = int(labels_ws.max())
    if n_labels == 0:
        return []
    sizes = np.bincount(labels_ws.ravel(), minlength=n_labels + 1)[1:]
    keep = (sizes >= min_sz) & (sizes <= max_sz)
    if not np.any(keep):
        return []
    coms = np.asarray(
        ndi.center_of_mass(labels_ws, labels=labels_ws, index=np.flatnonzero(keep) + 1),
        dtype=np.float64,
    )
    coms += [s.start for s in sl]
    return list(map(tuple, coms))


def test_bincount_centroids_match_center_of_mass():
    # Random blobs give irregular label shapes, unlike spheres
    noise = ndi.gaussian_filter(np.random.default_rng(0).normal(size=SHAPE), 2)
    labels, n = ndi.label(noise > noise.std())
    assert n > 10
    sizes, centroids = helpers.basin_sizes_and_centroids(labels)
    index = np.arange(1, n + 1)
    np.testing.assert_array_equal(sizes, ndi.sum_labels(labels > 0, labels, index))
    np.testing.assert_allclose(centroids, ndi.center_of_mass(labels, labels, index), rtol=1e-12)


@pytest.mark.parametrize("filter_size", [5, 10])
@pytest.mark.parametrize("radii", [(1, 8), (4.5, 5.5), (20, 30)])
@pytest.mark.parametrize("case", CASES)
def test_watershed_matches_reference(case, radii, filter_size):
    seg = spheres(CASES[case], label=2)
    expected = reference_watershed(seg, 2, filter_size, *radii)
    got = localize.extract_particle_centroids_via_watershed(seg, 2, filter_size, *radii)
    assert isinstance(got, list) and len(got) == len(expected)
    if expected:
        np.testing.assert_allclose(got, expected, rtol=1e-12)


@pytest.mark.parametrize("case", ["single", "isolated", "touching"])
def test_picks_are_sphere_centers(case):
    picks = localize.extract_coordinates(spheres(CASES[case]), 3, 8)
    expected = np.array([center for center, _ in CASES[case]], dtype=float)
    picks = picks[np.lexsort(picks.T[::-1])]
    # Spheres that share a contact face split evenly, so their centers are recovered too
    np.testing.assert_allclose(picks, expected, atol=1e-9)


def test_absent_label_gives_no_picks():
    seg = spheres(CASES["single"], label=3)
    assert localize.extract_particle_centroids_via_watershed(seg, 2, 10, 1, 8) == []
    for label in (2, 4):  # below and above the largest label present
        assert localize.extract_coordinates(seg, 1, 8, label=label).size == 0


def test_disconnected_spheres_within_filter_size(monkeypatch):
    """Two radius-4 spheres closer than filter_size must each keep their own voxels."""
    centers = np.array([(15, 20, 20), (20, 25, 26)])
    assert np.linalg.norm(centers[1] - centers[0]) < 10
    seg = spheres([(c, 4) for c in centers])
    assert ndi.label(seg, structure=np.ones((3, 3, 3)))[1] == 2  # not even corner contact

    basins = []

    def spy(labels):
        result = helpers.basin_sizes_and_centroids(labels)
        basins.append(result[0])
        return result

    monkeypatch.setattr(localize, "basin_sizes_and_centroids", spy)
    # max_radius=4 caps the size at 4/3*pi*4^3 = 268 voxels
    picks = localize.extract_coordinates(seg, 2, 4, filter_size=10)

    # A discrete radius-4 sphere is 257 voxels. The 6-connected opening removes none of
    # them: even the six axial tips are covered by a cross centered one voxel inwards.
    np.testing.assert_array_equal(basins[0], [257, 257])
    np.testing.assert_allclose(picks[np.argsort(picks[:, 0])], centers, atol=1e-9)


def test_timings_accumulate_without_changing_picks():
    seg = spheres(CASES["isolated"])
    timings = {}
    picks = localize.extract_coordinates(seg, 3, 8, timings=timings)
    assert set(timings) == STAGES
    first = dict(timings)
    localize.extract_coordinates(seg, 3, 8, timings=timings)
    assert all(timings[stage] > first[stage] for stage in STAGES)
    np.testing.assert_array_equal(picks, localize.extract_coordinates(seg, 3, 8))


def test_remove_repeated_picks_still_importable_from_localize():
    assert localize.remove_repeated_picks is helpers.remove_repeated_picks
