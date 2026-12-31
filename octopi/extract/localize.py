from octopi.extract.helpers import (
    basin_sizes_and_centroids,
    binary_opening_torch,
    count,
    crop_label_mask,
    crop_label_mask_torch,
    distance_and_maxima_torch,
    is_out_of_memory,
    remove_repeated_picks,
    resolve_device,
    search_caps,
    stage_timer,
    upload_segmentation,
)
from octopi.extract.scheduling import WHOLE_CROP, GpuSlot, slab_bounds
from skimage.segmentation import watershed

from typing import Dict, List, Optional, Tuple
from copick_utils.io import readers
import scipy.ndimage as ndi
import numpy as np
import warnings

FOUR_THIRDS_PI = 4.0/3.0 * np.pi  # reuse


############################# ENTRY POINTS #########################

def extract_coordinates(
        seg: np.ndarray,
        min_radius: float,
        max_radius: float,
        label: int = 1,
        method: str = 'watershed',
        filter_size: int = 10,
        timings: Optional[Dict[str, float]] = None,
        device: str = 'auto',
        seg_gpu=None,
        counters: Optional[Dict[str, int]] = None,
        gpu_slot: GpuSlot = GpuSlot(),
) -> np.ndarray:
    """
    Extract 3D particle coordinates from a segmentation array.

    Args:
        seg (np.ndarray): Integer-labeled segmentation volume [Z, Y, X].
            Each unique integer corresponds to a different particle class.
        min_radius (float): Minimum accepted particle size in Angstroms.
        max_radius (float): Maximum accepted particle size in Angstroms.
        label (int): Integer value in ``seg`` corresponding to the particle class to extract. Default: 1.
        method (str): Localization algorithm — ``'watershed'`` or ``'com'``
            (center of mass). Default: ``'watershed'``.
        filter_size (int): Gaussian filter size for watershed peak detection.
            Ignored when ``method='com'``. Default: 10.
        timings (dict, optional): If given, seconds spent in each watershed stage are
            added to it, keyed by stage name. Ignored when ``method='com'``. Default: None.
        device (str): ``'auto'`` (CUDA if available), ``'cpu'``, ``'cuda'`` or ``'cuda:N'``.
            Both give the same picks; ``method='com'`` always runs on CPU. Default: ``'auto'``.
        seg_gpu (torch.Tensor, optional): ``seg`` already on ``device``, to avoid uploading it
            again for every class. Default: None.
        counters (dict, optional): If given, the route taken (``gpu_route``, ``cpu_route``,
            ``oom_fallback``, ``budget_fallback``) and the GPU distance-transform events
            (``slabbed``, ``cap_reached``, ``cap_recomputed``, ``cpu_transform``) are counted
            in it. Default: None.
        gpu_slot (GpuSlot): Limits on the use of the GPU when several processes share it.
            Default: no limits.

    Returns:
        points (np.ndarray): Array of 3D coordinates with shape (N, 3).
    """

    # Input validation with error handling
    if label <= 0:
        raise ValueError("Label must be a positive integer corresponding to a segmentation label.")
    elif label > seg.max():
        return np.empty((0, 3))  # No such label in segmentation; return empty array

    if method not in ['watershed', 'com']:
        raise ValueError(f"Invalid method '{method}'. Expected 'watershed' or 'com'.")

    tomo_size = np.array(seg.shape, dtype=float)
    margin = tomo_size * 0.005

    # Core Extraction
    points = None
    if method == 'watershed':
        device = resolve_device(device)
        if device != 'cpu':
            points = extract_particle_centroids_via_watershed_gpu(
                seg if seg_gpu is None else seg_gpu, label, filter_size, min_radius, max_radius,
                device=device, timings=timings, counters=counters, slot=gpu_slot)
            if points is not None:
                count(counters, 'gpu_route')
        if points is None:
            points = extract_particle_centroids_via_watershed(
                seg, label, filter_size, min_radius, max_radius, timings=timings)
            count(counters, 'cpu_route')
    else:
        points = extract_particle_centroids_via_com(seg, label, min_radius, max_radius)
        count(counters, 'cpu_route')
    points = np.array(points)

    # Post-process: remove duplicates and filter out picks near borders
    if points.size > 2:
        points = remove_repeated_picks(points, min_radius)

        keep = (
            (points[:, 0] >= margin[0]) & (points[:, 0] <= (tomo_size[0] - margin[0])) &
            (points[:, 1] >= margin[1]) & (points[:, 1] <= (tomo_size[1] - margin[1])) &
            (points[:, 2] >= margin[2]) & (points[:, 2] <= (tomo_size[2] - margin[2]))
        )
        points = points[keep]
    return points


def process_localization(
    run,
    objects,
    seg_info: Tuple[str, str, str],
    method: str = 'com',
    voxel_size: float = 10,
    filter_size: int = 10,
    radius_min_scale: float = 0.5,
    radius_max_scale: float = 1.0,
    pick_session_id: str = '1',
    pick_user_id: str = 'octopi',
    device: str = 'auto',
    gpu_slot: GpuSlot = GpuSlot()
    ) -> Dict[str, Dict[str, int]]:
    """
    Process localization for a given run and set of objects.

    Args:
        run: The run object.
        objects: List of objects to process.
        seg_info (Tuple[str, str, str]): Segmentation information (name, user_id, session_id).
        method (str): Localization method ('com' or 'watershed').
        voxel_size (float): Size of a voxel.
        filter_size (int): Filter size for watershed peak detection.
        radius_min_scale (float): Minimum radius scale.
        radius_max_scale (float): Maximum radius scale.
        pick_session_id (str): Session ID for picks.
        pick_user_id (str): User ID for picks.
        device (str): 'auto', 'cpu', 'cuda' or 'cuda:N' (watershed only; 'com' runs on CPU).
        gpu_slot (GpuSlot): Limits on the use of the GPU when several processes share it.

    Returns:
        counters (dict): For each object, the counters of ``extract_coordinates``.
    """

    # Get Segmentation with Error Handling
    try:
        seg = readers.segmentation(
            run, float(voxel_size),
            seg_info[0],
            user_id=seg_info[1],
            session_id=seg_info[2],
            raise_error=False)

        if seg is None:
            print(f"No segmentation found for {run.name}.")
            return {}

    except Exception as e:
        print(f"[ERROR] - Occurred while reading segmentation from {run.name}: {e}")
        return {}

    # Upload once and share between classes. If it does not fit, every class tries
    # again by itself and falls back to CPU in extract_coordinates.
    seg_gpu = None
    device = resolve_device(device) if method == 'watershed' else 'cpu'
    if device != 'cpu':
        try:
            seg_gpu = upload_segmentation(seg, device)
        except RuntimeError as e:
            if not is_out_of_memory(e):
                raise

    # Save results back to CoPick
    counters = {}
    for obj in objects:
        
        name, label, particle_radius  = obj
        
        # Extract Particle Radius from Root
        min_radius = particle_radius * radius_min_scale / voxel_size
        max_radius = particle_radius * radius_max_scale / voxel_size

        points = extract_coordinates(
            seg, min_radius, max_radius,
            label, method, filter_size,
            device=device, seg_gpu=seg_gpu, counters=counters.setdefault(name, {}),
            gpu_slot=gpu_slot,
        )

        if points.size > 2:

            # Swap to (X,Y,Z) for CoPick; downstream expects (N,3) in XYZ order
            points = points[:,[2,1,0]] 
            points *= voxel_size

            picks = run.new_picks(
                object_name=name, session_id=pick_session_id,
                user_id=pick_user_id, exist_ok=True)

            orientations = np.zeros([points.shape[0], 4, 4])
            orientations[:, :3, :3] = np.identity(3)
            orientations[:, 3, 3] = 1

            picks.from_numpy(points, orientations)
        else:
            print(f"{run.name} didn't have any available picks for {name}!")

    return counters


######################### CORE LOCALIZATION METHODS #########################


def extract_particle_centroids_via_watershed(
    segmentation,
    segmentation_idx,
    maxima_filter_size,
    min_particle_radius,
    max_particle_radius,
    timings=None
):
    """
    Centroids [Z, Y, X] of the watershed basins of one label whose volume lies between
    those of spheres with the given radii (voxels). CPU route.
    """
    if not maxima_filter_size or maxima_filter_size <= 0:
        raise ValueError("Enter a Non-Zero Filter Size!")

    mark = stage_timer(timings)

    crop = crop_label_mask(segmentation, segmentation_idx)
    mark('crop')
    if crop is None:
        print(f"No segmentation with label {segmentation_idx} found.")
        return []
    mask_c, offset = crop
    del crop

    # single-pass morphology (denoise speckles); 6-conn structure == ball(1)
    structure = ndi.generate_binary_structure(3, 1)
    opened = ndi.binary_opening(mask_c, structure=structure)
    del mask_c
    mark('opening')
    if not opened.any():
        return []

    # EDT on bool, result as float32
    dist = ndi.distance_transform_edt(opened).astype(np.float32, copy=False)
    mark('edt')

    # local maxima: size= triggers SciPy's separable 1D path (much faster than footprint=)
    local_max = (dist == ndi.maximum_filter(dist, size=maxima_filter_size))
    local_max &= opened  # restrict to mask; avoids borders/zeros
    mark('max_filter')

    return _watershed_centroids(
        dist, opened, local_max, offset, min_particle_radius, max_particle_radius, mark)


def extract_particle_centroids_via_watershed_gpu(
    segmentation,
    segmentation_idx,
    maxima_filter_size,
    min_particle_radius,
    max_particle_radius,
    device='cuda',
    timings=None,
    counters=None,
    slot=GpuSlot()
):
    """
    Same result as ``extract_particle_centroids_via_watershed``, with the opening, distance
    transform and max filter on a torch device. The watershed runs on CPU on identical inputs.
    Returns None if the GPU does not have enough memory.

    ``segmentation`` is an array, or a tensor from ``upload_segmentation`` to reuse an upload.
    ``slot`` is held only while the device is in use.
    """
    import torch
    if not maxima_filter_size or maxima_filter_size <= 0:
        raise ValueError("Enter a Non-Zero Filter Size!")

    on_cuda = torch.device(device).type == 'cuda'
    mark = stage_timer(timings, sync=(lambda: torch.cuda.synchronize(device)) if on_cuda else None)

    with slot.semaphore:
        mark('wait')
        try:
            result = _gpu_stages(
                segmentation, segmentation_idx, maxima_filter_size, max_particle_radius,
                device, slot.budget, counters, mark)
        except RuntimeError as e:
            if not is_out_of_memory(e):
                raise
            warnings.warn(f"{device} ran out of memory for label {segmentation_idx}; using the CPU instead.")
            count(counters, 'oom_fallback')
            result = None
        # Give the memory to the next slot holder. This has to wait until the except block
        # is left, because the traceback keeps the tensors alive.
        if on_cuda:
            torch.cuda.empty_cache()
        mark('release')
    if not result:
        return result

    opened, offset, distances = result
    if distances is None:
        # Blob too thick for the capped search, or for a slab: exact transform on CPU
        count(counters, 'cpu_transform')
        dist = ndi.distance_transform_edt(opened).astype(np.float32, copy=False)
        local_max = (dist == ndi.maximum_filter(dist, size=maxima_filter_size)) & opened
    else:
        # scipy also takes a float64 square root of the integer and we then cast to float32;
        # doing it here, not on the GPU, keeps the watershed input bit-identical
        d2, local_max = distances
        dist = np.empty(d2.shape, dtype=np.float32)
        np.sqrt(d2, out=dist, dtype=np.float64, casting='same_kind')
    mark('edt')

    return _watershed_centroids(
        dist, opened, local_max, offset, min_particle_radius, max_particle_radius, mark)


def _gpu_stages(segmentation, label, filter_size, max_radius, device, budget, counters, mark):
    """
    The part of the GPU route that uses the GPU.

    Returns:
        (opened, offset, (d2, local_max)) as host arrays, with None for the last pair if it has
        to be computed on CPU; [] if the label is absent; None if ``budget`` is too small.
    """
    if budget is not None and np.prod(segmentation.shape) * WHOLE_CROP > budget:
        count(counters, 'budget_fallback')
        return None

    segmentation = upload_segmentation(segmentation, device)
    mark('transfer')

    crop = crop_label_mask_torch(segmentation, label)
    mark('crop')
    if crop is None:
        print(f"No segmentation with label {label} found.")
        return []
    mask_c, offset = crop
    del crop

    opened = binary_opening_torch(mask_c)
    del mask_c
    mark('opening')
    if not opened.any():
        return []

    distances = None
    for attempt, cap in enumerate(search_caps(max_radius)):
        slabs = slab_bounds(tuple(opened.shape), cap + filter_size // 2, budget)
        if slabs is None:
            break
        if attempt > 0:
            count(counters, 'cap_recomputed')
        distances = distance_and_maxima_torch(opened, cap, filter_size, slabs)
        if distances is not None:
            break
        if attempt == 0:
            count(counters, 'cap_reached')
    if slabs is not None and len(slabs) > 1:
        count(counters, 'slabbed')
    mark('edt_max_filter')

    opened = opened.cpu().numpy()
    mark('transfer')
    return opened, offset, distances


def _watershed_centroids(dist, opened, local_max, offset, min_radius, max_radius, mark):
    """CPU tail shared by both watershed routes. Overwrites ``dist``."""
    # volumes from radii
    min_sz = FOUR_THIRDS_PI * (min_radius ** 3)
    max_sz = FOUR_THIRDS_PI * (max_radius ** 3)

    markers, _ = ndi.label(local_max)
    n_markers = int(markers.max())
    if n_markers == 0:
        return []

    # negate in place to skip an extra float32 ROI allocation for watershed input
    np.negative(dist, out=dist)
    labels_ws = watershed(dist, markers=markers, mask=opened)
    mark('watershed')

    # sizes and centroids in one pass, then keep basins within the size limits
    sizes, coms = basin_sizes_and_centroids(labels_ws)
    keep = (sizes >= min_sz) & (sizes <= max_sz)
    points = list(map(tuple, coms[keep] + offset))
    mark('centroids')
    return points

def extract_particle_centroids_via_com(
        segmentation,
        segmentation_idx,
        min_particle_radius,
        max_particle_radius
    ):
    """
    Process a specific label in the segmentation, extract centroids, and save them as picks.

    Args:
        segmentation (np.ndarray): Multilabel segmentation array.
        segmentation_idx (int): The specific label from the segmentation to process.
        min_particle_size (int): Minimum size threshold for particles.
        max_particle_size (int): Maximum size threshold for particles.
    """

    # Calculate minimum and maximum particle volumes based on the given radii
    min_particle_size = (4 / 3) * np.pi * (min_particle_radius ** 3)
    max_particle_size = (4 / 3) * np.pi * (max_particle_radius ** 3)

    # Create a binary mask for the specific segmentation label
    label_objs, _ = ndi.label(segmentation == segmentation_idx)

    # Filter Candidates based on Object Size
    # Get the sizes of all objects
    object_sizes = np.bincount(label_objs.flat)

    # Filter the objects based on size
    valid_objects = np.where((object_sizes > min_particle_size) & (object_sizes < max_particle_size))[0]
    valid_objects = valid_objects[valid_objects != 0]

    # Estimate Coordinates from CoM for LabelMaps.
    return ndi.center_of_mass(
        np.ones_like(label_objs, dtype=np.float32),
        labels=label_objs,
        index=valid_objects,
    )
