from octopi.extract.helpers import (
    basin_sizes_and_centroids,
    crop_label_mask,
    remove_repeated_picks,
    stage_timer,
)
from skimage.segmentation import watershed

from typing import Dict, List, Optional, Tuple
from copick_utils.io import readers
import scipy.ndimage as ndi
import numpy as np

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
    if method == 'watershed':
        points = extract_particle_centroids_via_watershed(
            seg, label, filter_size, min_radius, max_radius, timings=timings)
    else:
        points = extract_particle_centroids_via_com(seg, label, min_radius, max_radius)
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
    pick_user_id: str = 'octopi'
    ):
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
            return

    except Exception as e:
        print(f"[ERROR] - Occurred while reading segmentation from {run.name}: {e}")
        return

    # Save results back to CoPick
    for obj in objects:
        
        name, label, particle_radius  = obj
        
        # Extract Particle Radius from Root
        min_radius = particle_radius * radius_min_scale / voxel_size
        max_radius = particle_radius * radius_max_scale / voxel_size

        points = extract_coordinates(
            seg, min_radius, max_radius,
            label, method, filter_size,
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


######################### CORE LOCALIZATION METHODS #########################


def extract_particle_centroids_via_watershed(
    segmentation,
    segmentation_idx,
    maxima_filter_size,
    min_particle_radius,
    max_particle_radius,
    timings=None
):
    if not maxima_filter_size or maxima_filter_size <= 0:
        raise ValueError("Enter a Non-Zero Filter Size!")

    # volumes from radii
    min_sz = FOUR_THIRDS_PI * (min_particle_radius ** 3)
    max_sz = FOUR_THIRDS_PI * (max_particle_radius ** 3)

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
