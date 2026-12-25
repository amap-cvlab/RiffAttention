"""Load pinned LongLive presets or validate the output of offline calibration."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


SCHEME = (
    "tau_cal_0.90__tau_reuse_0.80__tau_dyn_0.90__tau_iou_0.70"
    "__lut_prompts_10__profiling_prompts_100"
)
_DATA = Path(__file__).resolve().parent / "data"
BUNDLED_ASSET_DIR = _DATA / SCHEME
_PRESETS = json.loads((_DATA / "presets.json").read_bytes())
_ALIASES = json.loads((_DATA / "preset_aliases.json").read_bytes())


def asset_directory(preset=SCHEME) -> Path:
    """Resolve a full release name or a legacy alias to the same bundled directory."""
    if isinstance(preset, str):
        name = _ALIASES.get(preset, preset)
        if name in _PRESETS:
            return _DATA / name
    raise ValueError(f"Unknown asset preset {preset!r}. Available presets: {', '.join(_PRESETS)}")


@dataclass(frozen=True)
class Assets:
    """Arrays are read-only. The first three axes are phase, layer and head."""

    lut: np.ndarray                # Key tile IDs per query tile, padded with -1.
    counts: np.ndarray             # Number of valid IDs per LUT row.
    eligible: np.ndarray           # True for fixed-LUT heads, False for online selection.
    budgets: np.ndarray            # Dynamic key tile count per query tile.
    lut_pruned_heads: np.ndarray   # Fixed heads whose derived LUT removed whole tiles.
    runtime_token_mask: np.ndarray # All False: tile 98 retains every valid token.


def _verified_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Calibration asset checksum mismatch: {path.name} ({path.parent.name})")
    return data


def load_assets(preset=SCHEME) -> Assets:
    """Verify the selected manifest and its five payloads, then load the tile-aligned policy."""
    directory = asset_directory(preset)
    manifest = json.loads(_verified_bytes(directory / "manifest.json", _PRESETS[directory.name]))
    files = manifest["files"]
    policy = json.loads(_verified_bytes(directory / "lut_policy.json", files["lut_policy.json"]))
    latent = json.loads(_verified_bytes(directory / "latent_policy.json", files["latent_policy.json"]))
    # The parent LUT is the reference for checking whole-tile pruning.
    _verified_bytes(directory / "parent_lut.npz", files["parent_lut.npz"])
    with np.load(BytesIO(_verified_bytes(directory / "derived_lut.npz", files["derived_lut.npz"])),
                 allow_pickle=False) as archive:
        lut = archive["lut"]
        counts = archive["counts"]
    with np.load(BytesIO(_verified_bytes(directory / "budgets.npz", files["budgets.npz"])),
                 allow_pickle=False) as archive:
        budgets = archive[policy["budget_key"]]
    eligible = np.asarray(policy["sparse_eligible"], dtype=bool)
    pruned = np.asarray(latent["selected_heads"], dtype=bool)
    return _readonly_assets(lut, counts, eligible, budgets, pruned)


def _readonly_assets(lut, counts, eligible, budgets, pruned):
    token_mask = np.zeros_like(pruned)
    for array in (lut, counts, eligible, budgets, pruned, token_mask):
        array.flags.writeable = False
    return Assets(lut, counts, eligible, budgets, pruned, token_mask)


# The offline exporter can vary the calibration recipe, but the inference
# kernels have a fixed layout. Never infer their dimensions from a user file.
_GEOMETRY = dict(phases=5, layers=30, heads=12, query_tiles=37, key_tiles=148,
                 query_tokens=4680, key_tokens=18720, head_dim=128, query_tile_size=128,
                 tail_tokens=72, sparse_start_block0=3)
_HEADS = (5, 30, 12)
_ROWS = _HEADS + (37,)
_TILES = _ROWS + (148,)
_LUT_LAYOUT = dict(mask=(_TILES, np.bool_), lut=(_TILES, np.int16), counts=(_ROWS, np.int16),
                   q_valid_tokens=((37,), np.int32), k_valid_tokens=((148,), np.int32),
                   target=((), np.float64))
_PAYLOADS = {"lut_policy.json", "latent_policy.json", "parent_lut.npz", "derived_lut.npz", "budgets.npz"}


def _read_archive(directory, manifest, filename, layout):
    data = _verified_bytes(directory / filename, manifest["files"][filename])
    identities = manifest["arrays"][filename]
    arrays = {}
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(layout) or identities.keys() != layout.keys():
            raise ValueError(f"Unexpected arrays in {filename}")
        for key, (shape, dtype) in layout.items():
            array = archive[key]
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(f"Invalid shape or dtype for {filename}/{key}")
            identity = dict(shape=list(shape), dtype=array.dtype.str,
                            sha256=sha256(np.ascontiguousarray(array).data).hexdigest())
            if identities[key] != identity:
                raise ValueError(f"Array checksum or metadata mismatch for {filename}/{key}")
            arrays[key] = array
    return arrays


def _validate_lut(table, target, filename):
    valid = np.array([128] * 36 + [72])
    if (not np.array_equal(table["q_valid_tokens"], valid)
            or not np.array_equal(table["k_valid_tokens"], np.tile(valid, 4))
            or table["target"].item() != target):
        raise ValueError(f"Invalid token layout or LUT target in {filename}")
    mask, counts, lut = table["mask"], table["counts"], table["lut"]
    if np.any(counts < 1) or not np.array_equal(mask.sum(axis=-1), counts):
        raise ValueError(f"Invalid tile counts in {filename}")
    # Exported rows list exactly the mask's tile IDs in ascending order, then -1.
    ids = np.arange(148, dtype=np.int16)
    active = ids < counts[..., None]
    if np.any(lut[~active] != -1) or not np.array_equal(lut[active], np.broadcast_to(ids, mask.shape)[mask]):
        raise ValueError(f"Invalid tile IDs or padding in {filename}")


def _read_bundle(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if (manifest["schema_version"] != 1 or manifest["kind"] != "median100_perquery_inference_results_v1"
            or manifest["geometry"] != _GEOMETRY or manifest["files"].keys() != _PAYLOADS):
        raise ValueError("Expected a six-file LongLive tile-aligned calibration bundle (schema 1)")
    files = manifest["files"]
    policy = json.loads(_verified_bytes(directory / "lut_policy.json", files["lut_policy.json"]))
    latent = json.loads(_verified_bytes(directory / "latent_policy.json", files["latent_policy.json"]))
    if (policy["schema_version"] != 4 or latent["schema_version"] != 1
            or policy["phase_names"] != ["denoise_0", "denoise_1", "denoise_2", "denoise_3", "cache_update"]
            or policy["cache_update_step0"] != 4 or policy["sparse_steps0"] != list(range(5))
            or latent["phases0"] != list(range(5))
            or policy["budget_axes"] != ["phase", "layer", "head", "query_tile"]
            or policy["budget_shape"] != list(_ROWS) or latent["full_drop_tile_ids0"] != list(range(37, 98))):
        raise ValueError("Incompatible phase, budget or pruning layout")
    eligible = np.asarray(policy["sparse_eligible"])
    pruned = np.asarray(latent["selected_heads"])
    if any(a.dtype != np.bool_ or a.shape != _HEADS for a in (eligible, pruned)) or np.any(pruned & ~eligible):
        raise ValueError("Expected boolean head maps with pruning limited to fixed heads")

    params = manifest["parameters"]
    count = params["calibration_prompt_count"]
    if (type(count) is not int or count < 1 or count != policy["stability_prompt_count"]
            or count != policy["budget_prompt_count"]
            or not 0 <= params["head_median_threshold"] == policy["acceptance_threshold"] <= 1
            or not 0 <= params["iou_threshold_percent"] == latent["threshold_percent"] <= 100):
        raise ValueError("Calibration thresholds or prompt counts disagree with the policies")
    target, dynamic = params["lut_target"], params["dynamic_target"]
    key = policy["budget_key"]
    if (not 0 < target <= 1 or not 0 < dynamic <= 1 or policy["lut_construction_target"] != target
            or policy["dynamic_budget_target"] != dynamic or key != f"k{round(100 * dynamic)}"):
        raise ValueError("Inconsistent calibration targets or budget key")
    budgets = _read_archive(directory, manifest, "budgets.npz", {key: (_ROWS, np.int16)})[key]
    if np.any(budgets[eligible]) or np.any((budgets[~eligible] < 1) | (budgets[~eligible] > 148)):
        raise ValueError("Expected zero budgets for fixed heads and 1..148 for dynamic heads")

    parent = _read_archive(directory, manifest, "parent_lut.npz", _LUT_LAYOUT)
    _validate_lut(parent, target, "parent_lut.npz")
    derived = _read_archive(directory, manifest, "derived_lut.npz", _LUT_LAYOUT)
    _validate_lut(derived, target, "derived_lut.npz")
    # Only whole historical tiles are dropped. Tile 98 always stays intact.
    expected = parent["mask"].copy()
    expected[..., 37:98] &= ~pruned[..., None, None]
    if not np.array_equal(expected, derived["mask"]):
        raise ValueError("Derived LUT does not match the parent LUT and pruning policy")
    return _readonly_assets(derived["lut"], derived["counts"], eligible, budgets, pruned)


def load_custom_assets(directory) -> Assets:
    """Check a local export against its own manifest before allocating GPU resources."""
    directory = Path(directory).expanduser().resolve()
    try:
        # An explicit path to a shipped preset must still match the release index.
        if directory.parent == _DATA.resolve() and directory.name in _PRESETS:
            return load_assets(directory.name)
        return _read_bundle(directory)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, BadZipFile) as error:
        raise ValueError(f"Invalid calibration bundle at {directory}: {error}") from error
