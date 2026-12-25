"""CPU reductions for dense teacher tile masses and selector-ranked prefixes.

Mass axes are (phase, layer, head, query tile, key tile).
"""

import numpy as np


HEAD_SHAPE = (5, 30, 12)
MASS_ATOL = 2e-6


def _check_mass(mass, expected_shape):
    if mass.shape != expected_shape or mass.dtype != np.float32:
        raise ValueError(f"Expected FP32 tile mass of shape {expected_shape}, got {mass.shape} {mass.dtype}")
    totals = mass.sum(axis=-1, dtype=np.float64)
    if not np.all(np.abs(totals - 1) <= MASS_ATOL) or mass.min() < 0:
        raise ValueError("Each tile mass row must be finite, nonnegative and sum to one")


def _lut_arrays(mask):
    nkeys = mask.shape[-1]
    ids = np.where(mask, np.arange(nkeys, dtype=np.int16), np.int16(nkeys))
    ids.sort(axis=-1)
    ids[ids == nkeys] = -1
    return {"mask": mask, "counts": mask.sum(axis=-1, dtype=np.int16), "lut": ids}


def build_parent(masses, target, *, unit_tokens=4680, tile_size=128):
    """Average A-group mass in prompt order; take the shortest target-reaching prefix."""
    if not 0 < target <= 1 or unit_tokens <= 0 or tile_size <= 0:
        raise ValueError("Invalid LUT target or tile size")
    valid = np.minimum(tile_size, unit_tokens - np.arange(0, unit_tokens, tile_size)).astype(np.int32)
    shape = HEAD_SHAPE + (len(valid), 4 * len(valid))
    mean = np.zeros(shape, dtype=np.float64)
    count = 0
    for mass in masses:
        _check_mass(mass, shape)
        mean += mass
        count += 1
    if count == 0:
        raise ValueError("Building the parent LUT requires calibration prompts")
    mean /= count

    mask = np.empty(shape, dtype=bool)
    for phase, phase_mass in enumerate(mean):
        # The key axis is in ascending tile ID order, which breaks equal-mass ties.
        order = np.argsort(-phase_mass, axis=-1, kind="stable")
        prefix = np.take_along_axis(phase_mass, order, axis=-1).cumsum(axis=-1)
        if not np.all(prefix[..., -1] >= target):
            raise ValueError("Parent LUT mass target is unreachable")
        length = (prefix >= target).argmax(axis=-1) + 1
        np.put_along_axis(mask[phase], order, np.arange(shape[-1]) < length[..., None], axis=-1)
    return dict(**_lut_arrays(mask), q_valid_tokens=valid, k_valid_tokens=np.tile(valid, 4),
                target=np.array(target, dtype=np.float64))


def minimum_budget(prefix_sum, prompt_count, target, atol):
    """For one block, threshold the mean prefix of the B prompts for each query tile."""
    if prompt_count <= 0 or not 0 <= atol < target <= 1:
        raise ValueError("Invalid budget target, tolerance, or prompt count")
    mean = prefix_sum / prompt_count
    if not np.all(np.abs(mean[..., -1] - 1) <= MASS_ATOL):
        raise ValueError("Full selector support failed to recover unit mass")
    passed = mean >= target - atol
    if not passed[..., -1].all():
        raise ValueError("Dynamic budget mass target is unreachable")
    return (passed.argmax(axis=-1) + 1).astype(np.int16)


def classify_heads(worst_coverage, threshold):
    """The B-group median of per-prompt worst block coverage identifies fixed heads."""
    if worst_coverage.ndim != 4 or worst_coverage.shape[1:] != HEAD_SHAPE or not len(worst_coverage):
        raise ValueError("Expected worst coverage indexed by prompt, phase, layer and head")
    if not 0 <= threshold <= 1 or not np.all((0 <= worst_coverage) & (worst_coverage <= 1 + MASS_ATOL)):
        raise ValueError("Invalid fixed-head coverage or threshold")
    return np.quantile(worst_coverage, 0.5, axis=0, method="linear") >= threshold


def prune_parent(parent, eligible, iou_percent, *, unit_tokens=4680, tile_size=128):
    """Apply the strict H1..H5 versus H6 binary-token IoU test and drop only whole tiles."""
    if not 0 <= iou_percent <= 100 or unit_tokens % 3 or tile_size <= 0:
        raise ValueError("Invalid IoU threshold or latent frame geometry")
    mask = parent["mask"]
    qtiles = mask.shape[-2]
    if mask.shape != eligible.shape + (qtiles, 4 * qtiles) or qtiles != (unit_tokens + tile_size - 1) // tile_size:
        raise ValueError("Parent LUT geometry does not match the fixed-head policy")
    frame_tokens = unit_tokens // 3
    # The four logical units are the sink, two historical blocks (six frames), and the current block.
    positions = unit_tokens + np.arange(6 * frame_tokens).reshape(6, frame_tokens)
    tile_ids = positions // unit_tokens * qtiles + (positions % unit_tokens) // tile_size
    drop_start = int(tile_ids[0, 0])
    drop_stop = int(tile_ids[-1, 0])  # This tile also contains H6, so it is retained in full.
    selected = eligible & (mask.sum(-1) > mask[..., drop_start:drop_stop].sum(-1)).all(-1)
    any_active = np.zeros_like(eligible)
    for frame in tile_ids[:-1]:
        # Within a pair of tiles the binary LUT is constant. Count aligned tokens once per pair.
        pairs, weights = np.unique(np.stack((frame, tile_ids[-1]), axis=-1), axis=0, return_counts=True)
        before = mask[..., pairs[:, 0]]
        last = mask[..., pairs[:, 1]]
        active = before.any(axis=(-2, -1))
        any_active |= active
        intersection = ((before & last).sum(axis=-2, dtype=np.int32) * weights).sum(axis=-1)
        union = ((before | last).sum(axis=-2, dtype=np.int32) * weights).sum(axis=-1)
        selected &= ~active | (100 * intersection > iou_percent * union)
    selected &= any_active
    derived_mask = mask.copy()
    derived_mask[..., drop_start:drop_stop] &= ~selected[..., None, None]
    return selected, {**parent, **_lut_arrays(derived_mask)}
