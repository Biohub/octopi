"""Shared helpers for turning segmentation volumes into particle coordinates."""
from time import perf_counter
from typing import Callable, Dict, Optional, Tuple

from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import scipy.ndimage as ndi
import numpy as np


def stage_timer(timings: Optional[Dict[str, float]]) -> Callable[[str], None]:
    """
    Return ``mark(stage)``, which adds the seconds since the previous mark to ``timings[stage]``.
    With ``timings=None`` the returned function does nothing.
    """
    if timings is None:
        return lambda stage: None

    last = perf_counter()

    def mark(stage: str) -> None:
        nonlocal last
        now = perf_counter()
        timings[stage] = timings.get(stage, 0.0) + now - last
        last = now

    return mark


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
