"""Share GPUs between the CPU workers of `octopi localize`. Sizes are in bytes unless noted."""
from typing import ContextManager, Dict, List, NamedTuple, Optional, Tuple
from contextlib import nullcontext

GB = 1024 ** 3

# Measured, with some margin
CONTEXT = int(0.65 * GB)  # held by every process that uses a GPU, whatever it computes
WHOLE_CROP = 3           # per voxel: label mask, its crop and the opening, which are never slabbed
SLAB = 32                # per voxel of the slab: distance transform and max filter

MAX_SLOTS = 4            # GPU sections running at once on one GPU; more only compete for it
USABLE = 0.95            # share of the free memory to plan with
MIN_SLOT = 1 / 3         # smallest useful slot, as a share of what a whole volume needs


class GpuSlot(NamedTuple):
    """
    Right to use a GPU: hold ``semaphore`` while using it, and stay within ``budget`` bytes
    (None is unlimited). The uploaded volume and the CUDA context are not part of the budget.
    """
    semaphore: ContextManager = nullcontext()
    budget: Optional[int] = None


class GpuPlan(NamedTuple):
    device: str
    workers: int  # CPU processes that use this GPU
    slots: int    # how many of them may do so at the same time
    budget: int   # bytes per slot


def slot_size(voxels: int) -> int:
    """GPU memory that processes a crop of ``voxels`` in one piece."""
    return (1 + SLAB) * voxels  # 1: the opened mask of the crop


def slab_bounds(shape: Tuple[int, ...], halo: int, budget: Optional[int]) -> Optional[List[Tuple[int, int]]]:
    """
    Split the longest axis of ``shape`` into slabs which, with ``halo`` more planes on both
    sides, fit ``budget``. Returns the (start, stop) of each slab without its halo: a single
    one if everything fits, or None if a slab would be thinner than its halo.
    """
    n, voxels = max(shape), 1
    for size in shape:
        voxels *= size
    if budget is None or slot_size(voxels) <= budget:
        return [(0, n)]
    planes = (budget - voxels) // (SLAB * voxels // n)
    core = planes - 2 * halo
    if core < max(halo, 1):
        return None
    return [(start, min(start + core, n)) for start in range(0, n, core)]


def max_workers(free: int, voxels: int, upload: int) -> int:
    """Workers that fit on a GPU next to one slot of the smallest useful size."""
    room = USABLE * free - MIN_SLOT * slot_size(voxels)
    return max(0, int(room // (CONTEXT + upload)))


def assign_workers(n_workers: int, capacities: List[int]) -> List[int]:
    """
    GPU index of each worker: worker i uses GPU i mod N, skipping GPUs that are full.
    Shorter than ``n_workers`` if the GPUs cannot host them all.
    """
    left, assigned = list(capacities), []
    while len(assigned) < n_workers and any(left):
        for gpu in range(len(left)):
            if left[gpu] and len(assigned) < n_workers:
                left[gpu] -= 1
                assigned.append(gpu)
    return assigned


def plan_gpus(
    n_workers: int, free: Dict[str, int], voxels: int, upload: int
) -> Tuple[List[GpuPlan], List[int]]:
    """
    Decide how the workers share the GPUs.

    Args:
        n_workers (int): Workers wanted in total.
        free (dict): Free memory of each device.
        voxels (int): Voxels of a typical volume. Larger ones still work, in more slabs.
        upload (int): Size of that volume on the GPU, which every worker keeps there.

    Returns:
        plans: One entry per device.
        assigned: The index in ``plans`` of each worker; empty if no GPU has enough memory.
    """
    assigned = assign_workers(n_workers, [max_workers(f, voxels, upload) for f in free.values()])
    plans = []
    for index, (device, available) in enumerate(free.items()):
        workers = assigned.count(index)
        pool = int(USABLE * available) - workers * (CONTEXT + upload)
        slots = max(1, min(pool // slot_size(voxels), MAX_SLOTS, workers))
        plans.append(GpuPlan(device, workers, slots, max(pool, 0) // slots))
    return plans, assigned
