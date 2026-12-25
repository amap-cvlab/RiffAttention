"""Calibrate LongLive from a dense teacher, without a prebuilt LUT or observation archives."""
from datetime import datetime
from decimal import Decimal
from itertools import count
import json
from pathlib import Path
import platform

import numpy as np

from .build_math import HEAD_SHAPE, _check_mass, build_parent, classify_heads, minimum_budget, prune_parent
from .config import parse_config, prompt_digest
from .export import compatibility_report, export_bundle


FIRST_BLOCK = 4
MASS_SHAPE = HEAD_SHAPE + (37, 148)


def observe_rollout(teacher, prompt, seed, last_block, visit):
    """Require exactly one observation for each full-window block, phase and layer, in order."""
    calls = 0
    phases, layers, _ = HEAD_SHAPE

    def observe(block, phase, layer, q, k, v):
        nonlocal calls
        step, expected_layer = divmod(calls, layers)
        offset, expected_phase = divmod(step, phases)
        if (block, phase, layer) != (FIRST_BLOCK + offset, expected_phase, expected_layer) or block > last_block:
            raise RuntimeError(f"Unexpected dense observation at chunk {block}, phase {phase}, layer {layer}")
        visit(block, phase, layer, q, k)
        calls += 1

    teacher.rollout(prompt, seed=seed, last_block=last_block, observer=observe)
    expected = (last_block - FIRST_BLOCK + 1) * phases * layers
    if calls != expected:
        raise RuntimeError(f"Dense teacher emitted {calls} observations; expected {expected}")


def parent_observations(teacher, cfg, tile_mass):
    for index, prompt in enumerate(cfg.calibration, 1):
        print(f"LUT prompt {index}/{len(cfg.calibration)} · chunk {FIRST_BLOCK}", flush=True)
        mass = np.empty(MASS_SHAPE, dtype=np.float32)

        def collect(block, phase, layer, q, k):
            mass[phase, layer] = tile_mass(q, k).cpu().numpy()

        observe_rollout(teacher, prompt, cfg.seed, FIRST_BLOCK, collect)
        yield mass


def accumulate_observation(mask, mass, ranks, worst, prefix_sum):
    """Update the worst block coverage and the sum of selector-ordered mass prefixes."""
    _check_mass(mass, mask.shape)
    coverage = np.sum(mass * mask, axis=-1, dtype=np.float64).mean(axis=-1)
    np.minimum(worst, coverage, out=worst)
    ordered = np.take_along_axis(mass, ranks, axis=-1)
    prefix_sum += np.cumsum(ordered, axis=-1, dtype=np.float64)


def compute_policies(teacher, cfg, tile_mass, selector_rank):
    parent = build_parent(parent_observations(teacher, cfg, tile_mass), cfg.method["tau_cal"])
    n = len(cfg.profiling)
    worst = np.full((n, *HEAD_SHAPE), np.inf)
    # Keep one FP64 sum per temporal block. Prompt order matches the offline reduction.
    # Ranking every head here lets the same dense rollout serve both classification and budgeting.
    prefix_sums = np.zeros((cfg.last_block - FIRST_BLOCK + 1, *MASS_SHAPE), dtype=np.float64)
    for i, prompt in enumerate(cfg.profiling):
        print(f"Profiling prompt {i+1}/{n} · chunks {FIRST_BLOCK}–{cfg.last_block}", flush=True)

        def collect(block, phase, layer, q, k):
            mass = tile_mass(q, k).cpu().numpy()
            ranks = selector_rank(q, k).cpu().numpy()
            accumulate_observation(parent["mask"][phase, layer], mass, ranks, worst[i, phase, layer],
                                   prefix_sums[block - FIRST_BLOCK, phase, layer])

        observe_rollout(teacher, prompt, cfg.seed, cfg.last_block, collect)
    eligible = classify_heads(worst, cfg.method["tau_reuse"])
    budgets = np.zeros(MASS_SHAPE[:-1], dtype=np.int16)
    for block_sum in prefix_sums:
        k = minimum_budget(block_sum, n, cfg.method["tau_dyn"], cfg.method["dynamic_atol"])
        np.maximum(budgets, k, out=budgets)
    budgets[eligible] = 0
    percent = Decimal(str(cfg.method["tau_iou"])) * 100
    iou_percent = int(percent) if percent == int(percent) else float(percent)
    selected, derived = prune_parent(parent, eligible, iou_percent)
    settings = dict(lut_target=cfg.method["tau_cal"], head_median_threshold=cfg.method["tau_reuse"],
                    dynamic_target=cfg.method["tau_dyn"], dynamic_atol=cfg.method["dynamic_atol"],
                    iou_threshold_percent=iou_percent, first_block=FIRST_BLOCK,
                    last_block=cfg.last_block, calibration_prompt_count=n)
    return dict(parent=parent, derived=derived, eligible=eligible, selected=selected,
                budgets=budgets, settings=settings)


def run_directory(pattern, started):
    if "{timestamp}" not in str(pattern):
        pattern.mkdir(parents=True, exist_ok=True)
        if (pattern / "bundle").exists() or (pattern / "report.json").exists():
            raise FileExistsError(f"Calibration results already exist in {pattern}; select a new output directory")
        return pattern
    base = Path(str(pattern).replace("{timestamp}", started.strftime("%Y%m%d_%H%M%S")))
    for sequence in count():
        path = base if sequence == 0 else base.with_name(f"{base.name}_{sequence:02d}")
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue


def run(cfg):
    started = datetime.now().astimezone()
    if cfg.prompt_set == "public":
        print("Public prompts replace six of the ten original LUT inputs. "
              "The resulting assets may differ from the paper preset.", flush=True)
    if not cfg.model_root.is_dir():
        raise SystemExit(f"Missing model_root: {cfg.model_root}")
    output = run_directory(cfg.output, started)
    print(f"Model root: {cfg.model_root}\nOutput: {output}\nLoading dense LongLive teacher...", flush=True)
    import torch
    import triton
    from .dense import DenseTeacher
    from .kernels import selector_rank, tile_mass

    teacher = DenseTeacher(cfg.model_root)
    with torch.inference_mode():
        policies = compute_policies(teacher, cfg, tile_mass, selector_rank)
    provenance = dict(
        teacher="LongLive full attention", seed=cfg.seed, latent_frames=120,
        calibration_prompts=len(cfg.calibration), profiling_prompts=len(cfg.profiling),
        calibration_prompts_sha256=prompt_digest(cfg.calibration), profiling_prompts_sha256=prompt_digest(cfg.profiling),
        torch=str(torch.__version__), triton=triton.__version__, numpy=np.__version__,
        python=platform.python_version(), device=torch.cuda.get_device_name(),
    )
    folder = output / "bundle"
    export_bundle(folder, provenance=provenance, **policies)
    checks = compatibility_report(folder)
    report = dict(started=started.isoformat(), method=cfg.method, last_block=cfg.last_block,
                  prompt_set=cfg.prompt_set,
                  provenance=provenance, published_recipe=cfg.published_recipe, verification=checks)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Six assets: {folder}\nVerification: {output / 'report.json'}", flush=True)
    if checks["matches_published_bundle"]:
        print("All six files match the published inference assets.", flush=True)
    elif cfg.published_recipe:
        raise SystemExit("Published recipe produced different assets. Inspect the per-file and array checks in report.json.")
    else:
        print("Calibration completed with a custom bundle that differs from the published preset.")
    print(f"To use this bundle with generate.py, pass --asset-dir \"{folder}\"")


def main(argv=None):
    run(parse_config(argv))


if __name__ == "__main__":
    main()
