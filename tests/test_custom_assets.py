"""CPU-only checks for loading a freshly exported calibration bundle."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from calibration.calibration.export import export_bundle
from sparse_attn import assets


def _arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


class CustomAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name) / "export"
        preset = assets.load_assets()
        budgets = preset.budgets.copy()
        budgets[~preset.eligible] = 4
        cls.expected = replace(preset, budgets=budgets)
        export_bundle(
            cls.source,
            parent=_arrays(assets.BUNDLED_ASSET_DIR / "parent_lut.npz"),
            derived=_arrays(assets.BUNDLED_ASSET_DIR / "derived_lut.npz"),
            eligible=preset.eligible, selected=preset.lut_pruned_heads, budgets=budgets,
            settings=dict(lut_target=0.9, head_median_threshold=0.8, dynamic_target=0.87,
                          dynamic_atol=2e-6, iou_threshold_percent=70,
                          calibration_prompt_count=100, first_block=4, last_block=40),
            provenance={"source": "test"},
        )

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = shutil.copytree(self.source, Path(tmp.name) / "custom")
        self.manifest = self.directory / "manifest.json"

    def test_export_round_trip_is_read_only(self):
        result = assets.load_custom_assets(self.directory)
        self.assertIsInstance(result, assets.Assets)
        for name, expected in vars(self.expected).items():
            with self.subTest(array=name):
                actual = getattr(result, name)
                np.testing.assert_array_equal(actual, expected)
                self.assertFalse(actual.flags.writeable)

    def test_missing_parent_lut(self):
        (self.directory / "parent_lut.npz").unlink()
        with self.assertRaises(ValueError):
            assets.load_custom_assets(self.directory)

    def test_checksum_mismatch_on_valid_json(self):
        with (self.directory / "lut_policy.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaises(ValueError):
            assets.load_custom_assets(self.directory)

    def test_incompatible_geometry(self):
        manifest = json.loads(self.manifest.read_bytes())
        manifest["geometry"]["key_tiles"] = 147
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            assets.load_custom_assets(self.directory)

    def test_explicit_path_to_bundled_preset_still_checks_published_manifest(self):
        directory = self.directory.rename(self.directory.parent / assets.SCHEME)
        with patch.object(assets, "_DATA", directory.parent), self.assertRaisesRegex(ValueError, "manifest.json"):
            assets.load_custom_assets(directory)

    def test_manifest_parameters_must_match_policies(self):
        original = self.manifest.read_bytes()
        for key, value in (("calibration_prompt_count", 1), ("head_median_threshold", 0.7),
                           ("iou_threshold_percent", 75)):
            with self.subTest(parameter=key):
                manifest = json.loads(original)
                manifest["parameters"][key] = value
                self.manifest.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "thresholds or prompt counts"):
                    assets.load_custom_assets(self.directory)

    def test_array_identity_must_match_the_manifest(self):
        manifest = json.loads(self.manifest.read_bytes())
        manifest["arrays"]["budgets.npz"]["k87"]["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "budgets.npz"):
            assets.load_custom_assets(self.directory)

    def test_only_fixed_heads_can_be_pruned(self):
        path = self.directory / "latent_policy.json"
        policy = json.loads(path.read_bytes())
        selected = np.asarray(policy["selected_heads"])
        selected[~self.expected.eligible] = True
        policy["selected_heads"] = selected.tolist()
        path.write_text(json.dumps(policy))
        manifest = json.loads(self.manifest.read_bytes())
        manifest["files"][path.name] = sha256(path.read_bytes()).hexdigest()
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "fixed heads"):
            assets.load_custom_assets(self.directory)

    def _reject_rehashed_value(self, filename, key, value):
        path = self.directory / filename
        arrays = _arrays(path)
        array = arrays[key]
        array.flat[array.argmax()] = value
        np.savez_compressed(path, **arrays)
        manifest = json.loads(self.manifest.read_bytes())
        manifest["files"][filename] = sha256(path.read_bytes()).hexdigest()
        manifest["arrays"][filename][key]["sha256"] = sha256(array.tobytes()).hexdigest()
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            assets.load_custom_assets(self.directory)

    def test_dynamic_budget_exceeds_key_tiles(self):
        self._reject_rehashed_value("budgets.npz", "k87", 149)

    def test_out_of_range_key_tile_id(self):
        self._reject_rehashed_value("derived_lut.npz", "lut", 148)
