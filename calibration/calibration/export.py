"""Export a six-file tile-aligned policy and verify its published release identity."""

import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ARCHIVES = ("parent_lut.npz", "derived_lut.npz", "budgets.npz")
POLICIES = ("lut_policy.json", "latent_policy.json")
FILES = ARCHIVES + POLICIES + ("manifest.json",)
LUT_KEYS = ("mask", "counts", "lut", "q_valid_tokens", "k_valid_tokens", "target")
PHASES = ["denoise_0", "denoise_1", "denoise_2", "denoise_3", "cache_update"]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _json_bytes(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _write_json(path, data):
    path.write_bytes(_json_bytes(data))


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(array):
    array = np.asarray(array)
    return {"dtype": array.dtype.str, "shape": list(array.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(array).data).hexdigest()}


def _policy(name, settings, key, eligible, budgets):
    count = settings["calibration_prompt_count"]
    indices = settings.get("sample_indices0", list(range(count)))
    first, last = settings["first_block"], settings["last_block"]
    blocks = list(range(first - 1, last))
    tol = format(settings["dynamic_atol"], ".12g").replace("e-0", "e-")
    return dict(
        schema_version=4, name=name, lut_construction_target=settings["lut_target"],
        acceptance_threshold=settings["head_median_threshold"], acceptance_atol=0.0,
        acceptance_rule=(f"Median over {count} prompts of each prompt's minimum "
                         f"block{first}..{last} equal-Q-row coverage >= threshold"),
        stability_prompt_count=count, stability_prompt_indices0=indices,
        stability_blocks0=blocks, sparse_eligible=eligible.tolist(),
        sparse_steps0=list(range(len(PHASES))), cache_update_step0=4, phase_names=PHASES,
        dynamic_budget_target=settings["dynamic_target"], dynamic_budget_atol=settings["dynamic_atol"],
        budget_key=key, budget_shape=list(budgets.shape),
        budget_axes=["phase", "layer", "head", "query_tile"],
        budget_layout="phase_layer_head_query_tile", budget_prompt_count=count,
        budget_prompt_indices0=indices, budget_blocks0=blocks,
        budget_prompt_aggregation="mean_cumulative_mass_before_threshold",
        budget_time_aggregation="maximum_of_per_window_minimum_k",
        budget_query_aggregation="none_each_query_tile_separately",
        budget_each_prompt_guaranteed=False,
        budget_rule=("Per Q tile: max over blocks of minimum k with mean prompt "
                     f"cumulative exact-selector mass >= target-{tol}"),
        sparse_heads_per_step=eligible.sum((1, 2)).tolist(),
        dynamic_heads_per_step=(~eligible).sum((1, 2)).tolist(),
        query_tile_index="Local raster-order query tile within each 4680-token generation/cache window",
        no_iou_during_calibration=True, teacher="native_dense_all_five_phases")


def _latent_policy(settings, selected):
    # The release schema includes the old partial-tile metadata. Its loader uses
    # selected_heads for whole-tile pruning and always disables token masking.
    count = settings["calibration_prompt_count"]
    return dict(schema_version=1, metric="min_nonempty_predecessor_symmetric_iou_token_k_equal_qtile",
                comparison="strict_greater_than", threshold_percent=settings["iou_threshold_percent"],
                selected_heads=selected.tolist(), phases0=list(range(len(PHASES))),
                includes_cache_update=True, keep_existing_lut_support=True, replaces_block_iou=True,
                full_drop_tile_ids0=list(range(37, 98)),
                partial_tile=dict(tile_id0=98, masked_offsets0=[0, 48], retained_offsets0=[48, 128]),
                empty_predecessor="skip; all empty excludes head", nonempty_retained_qrow_required=True,
                no_head_reclassification=True, no_budget_change=True,
                head_policy=f"{count}_prompt_median_of_per_prompt_min_block_coverage")


def _statistics(derived, eligible, selected, budgets, first, last):
    rows = budgets.shape[-1]
    key_tiles = derived["mask"].shape[-1]
    fixed_tiles = np.where(eligible[..., None], derived["counts"], 0).sum(axis=(1, 2, 3))
    dynamic_tiles = budgets.sum(axis=(1, 2, 3))
    mixed_tiles = fixed_tiles + dynamic_tiles
    dense_prefix = sum(i * rows for i in range(1, first)) * budgets.size
    windows = last - first + 1
    return dict(fixed_heads_by_phase=eligible.sum((1, 2)).tolist(),
                dynamic_heads_by_phase=(~eligible).sum((1, 2)).tolist(),
                iou_heads_by_phase=selected.sum((1, 2)).tolist(),
                fixed_tiles_by_phase=fixed_tiles.tolist(), dynamic_tiles_by_phase=dynamic_tiles.tolist(),
                mixed_tiles_by_phase=mixed_tiles.tolist(), dense_prefix_virtual_tiles=dense_prefix,
                full_video_virtual_tiles=dense_prefix + windows * int(mixed_tiles.sum()),
                dense_reference_full_video_virtual_tiles=dense_prefix + windows * budgets.size * key_tiles,
                full_video_boundary_removed_token_pairs=0, boundary_partial_tile_remains_counted=True,
                scope="Virtual QK work proxy, not measured latency; no physical KV compression")


def export_bundle(folder, *, parent, derived, eligible, selected, budgets, settings, provenance):
    """Publish atomically. Restore legacy metadata only on a full release digest match."""
    folder = Path(folder)
    if eligible.dtype != np.bool_ or selected.dtype != np.bool_ or eligible.shape != (5, 30, 12):
        raise ValueError("Expected boolean head maps [5,30,12]")
    if selected.shape != eligible.shape or np.any(selected & ~eligible):
        raise ValueError("Only fixed heads can have whole tiles pruned")
    if budgets.dtype != np.int16 or budgets.shape != (5, 30, 12, 37):
        raise ValueError("Expected int16 per-query budgets [5,30,12,37]")
    if np.any(budgets[eligible]) or np.any((budgets[~eligible] < 1) | (budgets[~eligible] > 148)):
        raise ValueError("Invalid fixed or dynamic budget")
    for lut in (parent, derived):
        if set(lut) != set(LUT_KEYS):
            raise ValueError(f"Expected LUT keys {LUT_KEYS}")
    params = {k: settings[k] for k in ("lut_target", "head_median_threshold", "dynamic_target",
                                       "iou_threshold_percent", "calibration_prompt_count")}
    key = f"k{round(100 * params['dynamic_target'])}"
    name = (f"lut{round(100 * params['lut_target'])}_median{round(100 * params['head_median_threshold'])}"
            f"_{key}_iou{params['iou_threshold_percent']}_n{params['calibration_prompt_count']}")
    arrays = {"parent_lut.npz": {k: parent[k] for k in LUT_KEYS},
              "derived_lut.npz": {k: derived[k] for k in LUT_KEYS}, "budgets.npz": {key: budgets}}
    geometry = dict(phases=5, layers=30, heads=12, query_tiles=37, key_tiles=148,
                    query_tokens=4680, key_tokens=18720, head_dim=128, query_tile_size=128,
                    tail_tokens=72, sparse_start_block0=settings["first_block"] - 1)

    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".calibration-", dir=folder.parent) as work:
        stage = Path(work) / "bundle"
        stage.mkdir()
        for filename, values in arrays.items():
            np.savez_compressed(stage / filename, **values)
        _write_json(stage / "lut_policy.json", _policy(name, settings, key, eligible, budgets))
        _write_json(stage / "latent_policy.json", _latent_policy(settings, selected))
        manifest = dict(schema_version=1, kind="median100_perquery_inference_results_v1", name=name,
                        geometry=geometry, parameters=params, provenance=provenance,
                        arrays={n: {k: _identity(a) for k, a in v.items()} for n, v in arrays.items()},
                        files={n: _sha(stage / n) for n in ARCHIVES + POLICIES},
                        statistics=_statistics(derived, eligible, selected, budgets,
                                               settings["first_block"], settings["last_block"]),
                        scope="Offline calibrated final assets; new-bundle GPU inference validation remains separate")
        expected = _release_checksums()
        if all(digest == expected["files"][name] for name, digest in manifest["files"].items()):
            # The inference release pins the entire manifest, including its historical
            # capture receipts and old tile-98 statistic. A matching reconstruction
            # can carry the immutable release manifest. The CLI records this run's
            # actual provenance separately.
            windows = settings["last_block"] - settings["first_block"] + 1
            boundary = derived["mask"][..., 98] & selected[..., None]
            legacy_pairs = windows * 48 * int((boundary * derived["q_valid_tokens"]).sum(dtype=np.int64))
            candidate = dict(manifest, provenance=expected["historical_manifest_provenance"],
                             statistics=dict(manifest["statistics"], full_video_boundary_removed_token_pairs=legacy_pairs))
            if hashlib.sha256(_json_bytes(candidate)).hexdigest() == expected["files"]["manifest.json"]:
                manifest = candidate
        _write_json(stage / "manifest.json", manifest)
        if not folder.exists():
            try:
                stage.rename(folder)
                return manifest
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        if (not folder.is_dir() or {p.name for p in folder.iterdir()} != set(FILES)
                or any(_sha(folder / n) != _sha(stage / n) for n in FILES)):
            raise FileExistsError(f"Output already exists with different contents: {folder}")
    return manifest



def _release_checksums():
    return _read_json(Path(__file__).resolve().parents[1] / "configs/release_checksums.json")


def compatibility_report(folder):
    """Compare all six bytestrings and all numerical arrays with published digests."""
    folder = Path(folder)
    expected = _release_checksums()
    files = {name: _sha(folder / name) == expected["files"][name] for name in FILES}
    arrays = {}
    for name in ARCHIVES:
        with np.load(folder / name, allow_pickle=False) as archive:
            # Include missing and additional keys when inspecting a custom recipe.
            keys = set(archive.files) | expected["arrays"][name].keys()
            arrays[name] = {
                key: key in archive.files and _identity(archive[key]) == expected["arrays"][name].get(key)
                for key in sorted(keys)
            }
    return {
        "matches_published_bundle": all(files.values()),
        "files": files,
        "arrays": arrays,
        "matches_published_arrays": all(all(checks.values()) for checks in arrays.values()),
    }
