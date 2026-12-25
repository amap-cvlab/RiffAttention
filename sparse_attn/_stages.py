# Upstream SLA kernel: Copyright (c) 2025 by SLA team. Licensed under Apache-2.0.
"""Triton launch tuning extracted from the causal adaptation of SLA.

The upstream kernel credits the SLA team (2025) and uses Apache-2.0.
This module retains the stage selection used by the tile-aligned implementation.
"""
import torch
import triton
from triton.runtime.errors import OutOfResources


MAX_NUM_STAGES = 3


def _shared_memory_limit(device):
    """Opt-in shared memory per SM, in bytes.

    torch only grew shared_memory_per_multiprocessor in 2.7 and this repo also runs
    on 2.6, so fall back to the number Triton itself compiles against, which is the
    opt-in maximum rather than the 48 KB default block limit.
    """
    limit = getattr(torch.cuda.get_device_properties(device),
                    "shared_memory_per_multiprocessor", None)
    if limit:
        return limit
    index = device.index if isinstance(device, torch.device) else device
    if index is None:
        index = torch.cuda.current_device()
    return triton.runtime.driver.active.utils.get_device_properties(index)["max_shared_mem"]


def estimate_num_stages(BLOCK_M, BLOCK_N, D, dtype_bytes, device):
    """Shared-memory budget estimate for the pipeline depth.

    Each pipeline stage buffers one K and one V tile; the Q tile stays resident
    for the whole kernel. Deliberately an over-estimate of per-stage cost, so it
    is only the starting point for the probe in _resolve_num_stages.
    """
    resident = BLOCK_M * D * dtype_bytes
    per_stage = 2 * BLOCK_N * D * dtype_bytes
    budget = _shared_memory_limit(device) - resident
    if budget < per_stage:
        return 1
    return max(1, min(MAX_NUM_STAGES, budget // per_stage))


def _kernel_stats(compiled):
    """(shared bytes, registers per thread, spilled bytes) of a launched kernel.

    n_regs / n_spills are filled in by the driver when the binary is loaded, so
    they are only available because every probe below is a real launch.
    """
    return (
        compiled.metadata.shared,
        getattr(compiled, "n_regs", None),
        getattr(compiled, "n_spills", None),
    )


def _resolve_num_stages(launch, est, device):
    """Probe around the estimate for the deepest pipeline the device can hold.

    Walks down from `est` until the kernel compiles, then walks up while a deeper
    pipeline still fits. Every probe is a real launch writing the same result, so
    the estimate being off in either direction only costs compile time.
    """
    limit = _shared_memory_limit(device)

    stages, stats = est, None
    while stages > 1:
        try:
            stats = _kernel_stats(launch(stages))
            break
        except OutOfResources:
            stages -= 1
    if stats is None:
        # Let a genuine failure at the shallowest depth surface to the caller.
        stages = 1
        stats = _kernel_stats(launch(stages))

    while stages < MAX_NUM_STAGES:
        try:
            deeper = _kernel_stats(launch(stages + 1))
        except OutOfResources:
            break
        if deeper[0] > limit:
            break
        stages, stats = stages + 1, deeper

    return (stages,) + stats
