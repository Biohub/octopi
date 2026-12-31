"""Tests for watershed localization on small synthetic label volumes."""
import json
import threading

import numpy as np
import pytest
import scipy.ndimage as ndi
import torch
from skimage.segmentation import watershed

from octopi.extract import helpers, localize, scheduling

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
    picks = localize.extract_coordinates(seg, 3, 8, timings=timings, device='cpu')
    assert set(timings) == STAGES
    first = dict(timings)
    localize.extract_coordinates(seg, 3, 8, timings=timings, device='cpu')
    assert all(timings[stage] > first[stage] for stage in STAGES)
    np.testing.assert_array_equal(picks, localize.extract_coordinates(seg, 3, 8, device='cpu'))


def test_remove_repeated_picks_still_importable_from_localize():
    assert localize.remove_repeated_picks is helpers.remove_repeated_picks


############################# GPU ROUTE #########################
# The torch code runs on CPU tensors here, so these tests need no GPU.

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]


def random_masks():
    """Irregular masks, all of which touch every face of the array."""
    rng = np.random.default_rng(1)
    noise = ndi.gaussian_filter(rng.normal(size=(23, 34, 41)), 1.5)
    masks = {
        "blobs": noise > 0,
        "dense": noise > -noise.std(),
        "speckle": rng.random((17, 20, 23)) > 0.2,
        "thin": rng.random((2, 30, 1)) > 0.1,
        "full": np.ones((15, 16, 17), dtype=bool),
    }
    for mask in masks.values():
        for axis in range(3):
            assert mask.take(0, axis).any() and mask.take(-1, axis).any()
    return masks


def exact_squared_distance(mask):
    return np.rint(ndi.distance_transform_edt(mask) ** 2).astype(np.int64)


@pytest.fixture
def same_picks(monkeypatch):
    """Check that both routes hand the watershed identical inputs and return identical picks."""
    tail = localize._watershed_centroids

    def check(seg, *args, device="cpu", budget=None):
        inputs = []

        def spy(dist, opened, local_max, offset, *rest):
            inputs.append((dist.copy(), opened.copy(), local_max.copy(), np.array(offset)))
            return tail(dist, opened, local_max, offset, *rest)

        monkeypatch.setattr(localize, "_watershed_centroids", spy)
        counters = {}
        expected = localize.extract_particle_centroids_via_watershed(seg, *args)
        got = localize.extract_particle_centroids_via_watershed_gpu(
            seg, *args, device=device, counters=counters, slot=scheduling.GpuSlot(budget=budget))
        assert got == expected  # exact, no tolerance
        assert len(inputs) in (0, 2)
        for a, b in zip(*inputs) if inputs else ():
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        return counters, got

    return check


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", random_masks())
def test_torch_opening_matches_scipy(name, device):
    mask = random_masks()[name]
    expected = ndi.binary_opening(mask, structure=ndi.generate_binary_structure(3, 1))
    got = helpers.binary_opening_torch(torch.from_numpy(mask).to(device)).cpu().numpy()
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [1, 2, 5, 10, 11, 24])  # 24 exceeds some of the arrays
@pytest.mark.parametrize("name", random_masks())
def test_torch_maximum_filter_matches_scipy(name, size, device):
    mask = random_masks()[name]
    values = np.random.default_rng(2).integers(0, 50, mask.shape).astype(np.float32) * mask
    got = helpers.maximum_filter_torch(torch.from_numpy(values).to(device), size).cpu().numpy()
    np.testing.assert_array_equal(got, ndi.maximum_filter(values, size=size))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cap", [1, 2, 3, 6, 40])
@pytest.mark.parametrize("name", [name for name in random_masks() if name != "full"])
def test_torch_squared_distance_is_exact_up_to_cap(name, cap, device):
    mask = random_masks()[name]
    expected = exact_squared_distance(mask)
    d2, reached = helpers.squared_distance_torch(torch.from_numpy(mask).to(device), cap)
    d2 = d2.cpu().numpy()
    exact = d2 <= cap ** 2
    np.testing.assert_array_equal(d2[exact], expected[exact])
    np.testing.assert_array_equal(exact, expected <= cap ** 2)  # nothing beyond the cap is missed
    assert reached == (expected.max() > cap ** 2)


def test_mask_without_background_reaches_the_cap():
    mask = torch.ones((9, 9, 9), dtype=torch.bool)  # outside the array is not background
    assert helpers.squared_distance_torch(mask, 20)[1]


def test_host_square_root_is_bit_identical_to_scipy():
    # A 1D ramp realises every perfect square; the random mask covers sums of squares
    for mask in (random_masks()["dense"], np.arange(256).reshape(1, 1, -1) > 0):
        d2 = exact_squared_distance(mask).astype(np.uint16)
        dist = np.empty(d2.shape, dtype=np.float32)
        np.sqrt(d2, out=dist, dtype=np.float64, casting="same_kind")
        expected = ndi.distance_transform_edt(mask).astype(np.float32)
        np.testing.assert_array_equal(dist.view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(dist, np.sqrt(d2.astype(np.float64)).astype(np.float32))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("filter_size", [5, 10])
@pytest.mark.parametrize("radii", [(1, 8), (4.5, 5.5), (20, 30)])
@pytest.mark.parametrize("case", CASES)
def test_gpu_route_matches_cpu_route(same_picks, case, radii, filter_size, device):
    same_picks(spheres(CASES[case], label=2), 2, filter_size, *radii, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_gpu_route_on_disconnected_spheres_and_random_masks(same_picks, device):
    _, picks = same_picks(spheres([((15, 20, 20), 4), ((20, 25, 26), 4)]), 1, 10, 2, 4, device=device)
    assert len(picks) == 2
    for mask in random_masks().values():
        same_picks(mask.astype(np.uint8), 1, 10, 0.5, 12, device=device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("particles, max_radius, expected", [
    # first cap 6: too short for radius 10, one doubling is enough
    ([((20, 28, 28), 10)], 4, {"cap_reached": 1, "cap_recomputed": 1}),
    # caps 3, 6, 12 are all too short for radius 16
    ([((20, 28, 28), 16)], 1, {"cap_reached": 1, "cap_recomputed": 2, "cpu_transform": 1}),
    # two merged particles, thicker together than one particle
    ([((20, 24, 24), 9), ((20, 27, 29), 9)], 6, {"cap_reached": 1, "cap_recomputed": 1}),
    ([((20, 24, 24), 9)], 9, {}),
])
def test_adaptive_cap(same_picks, particles, max_radius, expected, device):
    seg = spheres(particles)
    counters, _ = same_picks(seg, 1, 10, 0, max_radius, device=device)
    assert counters == expected

    # The size filter can drop these blobs, so also compare with the same caps and no size limit
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(localize, "search_caps", lambda _: helpers.search_caps(max_radius))
        counters, picks = same_picks(seg, 1, 10, 0, 30, device=device)
    assert counters == expected and len(picks) >= 1


@pytest.mark.parametrize("error", [
    torch.cuda.OutOfMemoryError("CUDA out of memory."), RuntimeError("CUDA error: out of memory")])
def test_out_of_memory_falls_back_to_cpu(monkeypatch, error):
    seg = spheres(CASES["isolated"])
    expected = localize.extract_coordinates(seg, 3, 8, device="cpu")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(localize, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(localize, "binary_opening_torch", fail)
    monkeypatch.setattr(localize, "upload_segmentation", lambda seg, device: torch.from_numpy(seg))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    counters = {}
    with pytest.warns(UserWarning, match="out of memory"):
        picks = localize.extract_coordinates(seg, 3, 8, device="cuda", counters=counters)
    np.testing.assert_array_equal(picks, expected)
    assert len(picks) == 3 and counters == {"oom_fallback": 1, "cpu_route": 1}


def test_other_gpu_errors_are_not_hidden(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("device-side assert")

    monkeypatch.setattr(localize, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(localize, "extract_particle_centroids_via_watershed_gpu", fail)
    with pytest.raises(RuntimeError, match="device-side assert"):
        localize.extract_coordinates(spheres(CASES["single"]), 3, 8)


def test_gpu_route_timings():
    timings = {}
    localize.extract_particle_centroids_via_watershed_gpu(
        spheres(CASES["isolated"]), 1, 10, 3, 8, device="cpu", timings=timings)
    assert set(timings) == STAGES - {"max_filter"} | {"wait", "transfer", "edt_max_filter", "release"}


def test_resolve_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert helpers.resolve_device("cpu") == helpers.resolve_device("auto") == "cpu"
    with pytest.raises(ValueError, match="available"):
        helpers.resolve_device("cuda")
    assert helpers.select_gpus("auto") == helpers.select_gpus("cpu") == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert [helpers.resolve_device(d) for d in ("auto", "cuda", "cuda:1")] == ["cuda", "cuda", "cuda:1"]
    assert helpers.select_gpus("auto") == ["cuda:0", "cuda:1"]
    assert (helpers.select_gpus("cuda"), helpers.select_gpus("cuda:1")) == (["cuda:0"], ["cuda:1"])
    for bad in ("cuda:2", "gpu", "cuda:x"):
        with pytest.raises(ValueError):
            helpers.resolve_device(bad)


@pytest.mark.parametrize("device", DEVICES)
def test_localize_command(tmp_path, device, monkeypatch):
    """`octopi localize` through its spawned pool, after CUDA was initialised in this process."""
    import octopi.workflows
    # the command has no device flag; pin what its automatic detection finds
    monkeypatch.setattr(octopi.workflows, "select_gpus", lambda _: ["cuda:0"] if device == "cuda" else [])
    import copick
    import yaml
    from click.testing import CliRunner
    from octopi.entry_points.run_localize import cli

    if device == "cuda":
        torch.zeros(1, device=device)
        assert torch.cuda.is_initialized()

    root = copick.from_string(json.dumps({
        "config_type": "filesystem", "name": "test", "description": "", "version": "1.0.0",
        "pickable_objects": [{"name": "ball", "is_particle": True, "label": 1, "radius": 60}],
        "overlay_root": f"local://{tmp_path}/overlay", "overlay_fs_args": {"auto_mkdir": True},
    }))
    config = tmp_path / "config.json"
    config.write_text(root.config.model_dump_json())
    seg = spheres(CASES["isolated"])
    root.new_run("run1").new_segmentation(
        voxel_size=10.0, name="predict", session_id="1", user_id="octopi", is_multilabel=True,
    ).from_numpy(seg)

    result = CliRunner().invoke(cli, [
        "--config", str(config), "--label", "1", "--n-procs", "1"],
        catch_exceptions=False)
    assert result.exit_code == 0

    picks = copick.from_file(str(config)).get_run("run1").get_picks("ball")[0].numpy()[0]
    expected = localize.extract_coordinates(seg, 3, 6, device="cpu")[:, ::-1] * 10
    assert len(expected) == 3
    np.testing.assert_array_equal(picks, expected)

    log = yaml.safe_load((tmp_path / "overlay/logs/localize-octopi_1.yaml").read_text())
    execution = log["execution"]
    gpus = execution.pop("gpus")
    if device == "cuda":
        assert gpus["cuda:0"].pop("slot_gb") > 0
    assert gpus == ({} if device == "cpu" else {"cuda:0": {"workers": 1, "slots": 1}})
    assert execution == {
        "device": device, "workers": 1, "slabbed": 0, "cpu_fallbacks": 0,
        "objects": {"ball": {"cpu_route" if device == "cpu" else "gpu_route": 1}}}


def test_gpu_route_accepts_unlimited_max_radius():
    """max_radius=inf (no upper size bound) must not break the search cap."""
    seg = spheres(CASES["isolated"])
    expected = localize.extract_particle_centroids_via_watershed(seg, 1, 10, 3, float("inf"))
    got = localize.extract_particle_centroids_via_watershed_gpu(seg, 1, 10, 3, float("inf"), device="cpu")
    assert len(expected) == len(CASES["isolated"])
    np.testing.assert_array_equal(got, expected)


############################# SLABS #########################


def budget_for(shape, planes):
    """Slot budget with room for slabs of ``planes`` planes, halo included."""
    voxels = int(np.prod(shape))
    return voxels + scheduling.SLAB * (voxels // max(shape)) * planes


def long_masks():
    """Masks with a long axis, so that small slabs cut through what is in them."""
    rng = np.random.default_rng(3)
    shape = (18, 150, 22)
    z, y, x = np.indices(shape)
    tube = (z - 9 - 3 * np.sin(y / 9)) ** 2 + (x - 11 - 4 * np.cos(y / 14)) ** 2 <= 16
    crowd = [((5 + 8 * (i % 2), 30 + 3 * i, 6 + 5 * (i % 3)), 4) for i in range(30)]
    noise = ndi.gaussian_filter(rng.normal(size=shape), 1.5)
    return {
        "random": noise > 0.2 * noise.std(),
        "speckle": rng.random(shape) > 0.05,
        "tube": tube,  # one component through every slab, touching both ends
        "crowded": spheres(crowd, shape=shape) > 0,
        "crowded, long axis first": spheres(crowd, shape=shape).transpose(1, 0, 2) > 0,
        "corners": np.pad(np.zeros((14, 146, 18), bool), 2, constant_values=True),
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("filter_size", [5, 10])
@pytest.mark.parametrize("core", [1, 7, 40])
@pytest.mark.parametrize("name", long_masks())
def test_slabs_do_not_change_distances_or_maxima(name, core, filter_size, device):
    mask = torch.from_numpy(long_masks()[name]).to(device)
    cap = int(np.ceil(np.sqrt(exact_squared_distance(mask.cpu().numpy()).max())))
    n = max(mask.shape)
    slabs = [(i, min(i + core, n)) for i in range(0, n, core)]
    whole = helpers.distance_and_maxima_torch(mask, cap, filter_size, [(0, n)])
    np.testing.assert_array_equal(whole[0], exact_squared_distance(mask.cpu().numpy()))
    for a, b in zip(whole, helpers.distance_and_maxima_torch(mask, cap, filter_size, slabs)):
        np.testing.assert_array_equal(a, b)
    # one voxel less must be noticed, however the mask is cut
    assert helpers.distance_and_maxima_torch(mask, cap - 1, filter_size, slabs) is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("planes", [36, 50])
@pytest.mark.parametrize("name", long_masks())
def test_slabbed_picks_match_cpu_route(same_picks, name, planes, device):
    mask = binary_opening_crop(long_masks()[name])
    counters, picks = same_picks(
        mask.astype(np.uint8), 1, 10, 0, 5, device=device, budget=budget_for(mask.shape, planes))
    # radius 5: cap 7 and halo 12, so 36 planes are the thinnest slab allowed
    assert counters.pop("slabbed", 0) == 1 or "cpu_transform" in counters
    if name != "corners":
        assert len(picks) >= 1


def binary_opening_crop(mask):
    """Crop to the bounding box, the shape that the budget of a class applies to."""
    return helpers.crop_label_mask(mask.astype(np.uint8), 1)[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("planes, expected", [
    # cap 5 is too short for radius 9. Cap 10 needs a halo of 15: 45 planes or more
    (50, {"slabbed": 1, "cap_reached": 1, "cap_recomputed": 1}),
    (40, {"cap_reached": 1, "cpu_transform": 1}),
    (20, {"cpu_transform": 1}),  # too thin even for the first cap
])
def test_cap_reached_in_slabs(same_picks, planes, expected, device):
    seg = spheres([((12, 12, 12), 9), ((12, 60, 12), 9), ((12, 107, 12), 9)], shape=(24, 120, 24))
    crop = binary_opening_crop(seg)
    counters, picks = same_picks(seg, 1, 10, 0, 3, device=device, budget=budget_for(crop.shape, planes))
    assert counters == expected
    assert localize.extract_coordinates(seg, 3, 10, device="cpu").shape == (3, 3)


def test_budget_below_the_unslabbed_steps_uses_the_cpu_route(monkeypatch):
    seg = spheres(CASES["isolated"])
    expected = localize.extract_coordinates(seg, 3, 8, device="cpu")
    monkeypatch.setattr(localize, "resolve_device", lambda device: "cuda")
    counters = {}
    picks = localize.extract_coordinates(
        seg, 3, 8, device="cuda", counters=counters, gpu_slot=scheduling.GpuSlot(budget=2 * seg.size))
    np.testing.assert_array_equal(picks, expected)
    assert counters == {"budget_fallback": 1, "cpu_route": 1}


@pytest.mark.parametrize("error, raised", [
    (None, None),
    (torch.cuda.OutOfMemoryError("CUDA out of memory."), None),
    (RuntimeError("device-side assert"), "device-side assert"),
])
def test_slot_is_held_only_during_the_gpu_stages(monkeypatch, error, raised):
    semaphore = threading.BoundedSemaphore(1)
    opening, tail, seen = localize.binary_opening_torch, localize._watershed_centroids, []

    def free():
        got = semaphore.acquire(blocking=False)
        if got:
            semaphore.release()
        return got

    def gpu_stage(mask):
        seen.append(("gpu", free()))
        if error is not None:
            raise error
        return opening(mask)

    def cpu_stage(*args):
        seen.append(("cpu", free()))
        return tail(*args)

    monkeypatch.setattr(localize, "binary_opening_torch", gpu_stage)
    monkeypatch.setattr(localize, "_watershed_centroids", cpu_stage)

    def run():
        return localize.extract_particle_centroids_via_watershed_gpu(
            spheres(CASES["single"]), 1, 10, 3, 8, device="cpu", slot=scheduling.GpuSlot(semaphore))

    if raised:
        with pytest.raises(RuntimeError, match=raised):
            run()
    elif error is not None:
        with pytest.warns(UserWarning, match="out of memory"):
            assert run() is None
    else:
        assert len(run()) == 1
    assert seen == [("gpu", False)] + ([("cpu", True)] if error is None else [])
    assert free()


############################# SCHEDULING #########################

VOXELS = 184 * 630 * 630


def test_slab_bounds():
    shape = (10, 100, 20)
    assert scheduling.slab_bounds(shape, 5, None) == [(0, 100)]
    assert scheduling.slab_bounds(shape, 50, scheduling.slot_size(20000)) == [(0, 100)]
    # 40 planes hold a core of 30
    assert scheduling.slab_bounds(shape, 5, budget_for(shape, 40)) == [(0, 30), (30, 60), (60, 90), (90, 100)]
    assert len(scheduling.slab_bounds(shape, 5, budget_for(shape, 15))) == 20
    for budget in (budget_for(shape, 14), 20000, 0):
        assert scheduling.slab_bounds(shape, 5, budget) is None


@pytest.mark.parametrize("n_workers, capacities, expected", [
    (3, [9], [0, 0, 0]),
    (1, [9, 9], [0]),
    (5, [9, 9], [0, 1, 0, 1, 0]),
    (6, [9, 9, 9, 9], [0, 1, 2, 3, 0, 1]),
    (8, [2, 9], [0, 1, 0, 1, 1, 1, 1, 1]),  # the first GPU is full
    (8, [0, 3], [1, 1, 1]),
    (4, [0, 0], []),
])
def test_assign_workers(n_workers, capacities, expected):
    assert scheduling.assign_workers(n_workers, capacities) == expected


@pytest.mark.parametrize("free_gb, n_workers, workers, whole_volume", [
    (47, 8, [8], True),
    (47, 32, [32], True),
    (8, 4, [4], True),
    (4, 2, [2], True),
    (3, 2, [2], False),       # fits, but only in slabs
    (4, 16, [4], False),      # cannot host 16 workers
    (1, 8, [0], False),
])
def test_plan_one_gpu(free_gb, n_workers, workers, whole_volume):
    free = int(free_gb * scheduling.GB)
    plans, assigned = scheduling.plan_gpus(n_workers, {"cuda:0": free}, VOXELS, VOXELS)
    plan = plans[0]
    assert [plan.workers] == workers and len(assigned) == plan.workers
    assert 1 <= plan.slots <= scheduling.MAX_SLOTS
    if plan.workers:
        assert plan.slots <= plan.workers
        assert (plan.budget >= scheduling.slot_size(VOXELS)) == whole_volume
        assert plan.budget >= scheduling.MIN_SLOT * scheduling.slot_size(VOXELS) - 1
        assert plan.slots * plan.budget + plan.workers * (scheduling.CONTEXT + VOXELS) <= free


def test_plan_several_gpus():
    gb = scheduling.GB
    plans, assigned = scheduling.plan_gpus(
        10, {"cuda:0": 47 * gb, "cuda:1": gb // 2, "cuda:2": 47 * gb}, VOXELS, VOXELS)
    assert [p.workers for p in plans] == [5, 0, 5] and assigned == [0, 2] * 5
    assert plans[0]._replace(device="") == plans[2]._replace(device="")


############################# SLURM #########################


@pytest.mark.parametrize("cap", [127, 128])
def test_squared_distance_matches_scipy_for_both_integer_widths(cap):
    """The search uses int16 up to cap 127 and int32 above; both must be exact within the cap."""
    mask = np.zeros((6, 40, 300), dtype=bool)
    mask[1:5, 4:36, 5:295] = True  # thick slab: distances up to 2 voxels, far below the cap
    mask[2, 20, 150] = False
    d2, reached = helpers.squared_distance_torch(torch.from_numpy(mask), cap)
    assert not reached
    expected = np.rint(ndi.distance_transform_edt(mask) ** 2)
    np.testing.assert_array_equal(d2.numpy(), expected)

    # a blob wider than the cap along every axis is reported as beyond it
    wide = torch.ones((2 * cap + 3,) * 2 + (3,), dtype=torch.bool)
    wide[0, 0, 0] = False
    assert helpers.squared_distance_torch(wide, cap)[1]


def test_replacement_worker_takes_the_place_of_the_dead_one():
    """A worker started after another died must inherit its place, and so its GPU."""
    import os
    import subprocess
    import sys
    from octopi.workflows import _claim_worker_place

    pids = [0, 0, 0]
    assert _claim_worker_place(pids) == 0 and pids[0] == os.getpid()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    pids[:] = [os.getpid(), dead.pid, os.getppid()]  # only the middle process is gone
    assert _claim_worker_place(pids) == 1 and pids[1] == os.getpid()


def test_planning_uses_the_largest_readable_segmentation(tmp_path):
    """Planning must size for the largest volume and skip runs whose segmentation cannot be read."""
    import copick
    from octopi.workflows import _segmentation_size

    root = copick.from_string(json.dumps({
        "config_type": "filesystem", "name": "test", "description": "", "version": "1.0.0",
        "pickable_objects": [{"name": "ball", "is_particle": True, "label": 1, "radius": 60}],
        "overlay_root": f"local://{tmp_path}/overlay", "overlay_fs_args": {"auto_mkdir": True},
    }))
    info = ("predict", "octopi", "1")
    for name, shape in (("small", (4, 6, 8)), ("large", (8, 10, 12)), ("broken", (4, 4, 4))):
        root.new_run(name).new_segmentation(
            voxel_size=10.0, name=info[0], user_id=info[1], session_id=info[2], is_multilabel=True,
        ).from_numpy(np.zeros(shape, dtype=np.uint8))
    broken = root.get_run("broken").get_segmentations(name=info[0])[0]
    import shutil
    shutil.rmtree(str(tmp_path / "overlay" / broken.path.split("overlay/")[-1] / "0"))

    runs = ["small", "broken", "missing", "large"]
    assert _segmentation_size(root, runs, info, 10.0) == (960, 960)
    assert _segmentation_size(root, ["broken", "missing"], info, 10.0) is None
