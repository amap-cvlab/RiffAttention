"""CPU regressions for the published LongLive tile-aligned calibration presets."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sparse_attn import assets


# Supplementary threshold sweeps and LUT calibration-size table.
# Each row is (template-guided heads, mean content-guided tile budget, pruned TG heads).
PAPER_PRESETS = {
    "default": (1377, 59.44, 172),
    "tau_cal_0.75": (52, 61.65, 0),
    "tau_cal_0.80": (61, 61.93, 0),
    "tau_cal_0.85": (735, 60.16, 56),
    "tau_cal_0.95": (1647, 49.25, 299),
    "tau_reuse_0.70": (1714, 55.73, 179),
    "tau_reuse_0.75": (1604, 62.00, 179),
    "tau_reuse_0.85": (899, 57.94, 131),
    "tau_reuse_0.90": (38, 61.20, 0),
    "tau_dyn_0.80": (1377, 38.79, 172),
    "tau_dyn_0.85": (1377, 47.47, 172),
    "tau_dyn_0.95": (1377, 77.49, 172),
    "tau_iou_0.50": (1377, 59.44, 669),
    "tau_iou_0.60": (1377, 59.44, 384),
    "tau_iou_0.80": (1377, 59.44, 28),
    "tau_iou_0.90": (1377, 59.44, 1),
    "lut_prompts_100": (1459, 56.56, 183),
    "lut_prompts_200": (1460, 57.78, 170),
}


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = assets.load_assets(assets.asset_directory().name)

    def test_effective_array_fingerprints(self):
        # Captured from the original tile-aligned loader on the same calibration.
        expected = {
            "lut": "587c9ef3c8509230237b7473aa421d2824de7573812396ccf20d2b73c0f34dea",
            "counts": "42c08b0f863a02a7e68c05627a69808996e4b91e0f8af10d3e34a73907becbbb",
            "eligible": "7581a3e79db03f9e167f3380736b5993461e6e4c9d577f2538ef62988d95d896",
            "budgets": "8d8c46a18ca0794571f354a0e51d635aeeaabe4f2ce023f4572c271ee47ed4ff",
            "runtime_token_mask": "09cec5a5bd8afffbb758753810a20c55ccb06a46d7bf54eda69ecd2ad645ef11",
            "lut_pruned_heads": "550e61f63d7396015d83762bb2308524a95344c4367c4c1578df8294a2c06d3c",
        }
        for name, digest in expected.items():
            with self.subTest(name=name):
                array = getattr(self.bundle, name)
                self.assertEqual(sha256(array.tobytes()).hexdigest(), digest)
                self.assertFalse(array.flags.writeable)

    def test_catalog_names_and_legacy_aliases(self):
        data = assets.BUNDLED_ASSET_DIR.parent
        catalog = json.loads((data / "presets.json").read_bytes())
        self.assertEqual({p.name for p in data.iterdir() if p.is_dir()}, set(catalog))
        self.assertEqual(len(catalog), 18)
        self.assertEqual(len(set(catalog.values())), len(catalog))
        self.assertEqual(assets.asset_directory("lut90_median80_k90_iou70_n100"), assets.asset_directory())
        for alias in PAPER_PRESETS:
            with self.subTest(alias=alias):
                directory = assets.asset_directory(alias)
                manifest = (directory / "manifest.json").read_bytes()
                params = json.loads(manifest)["parameters"]
                lut_count = {"lut_prompts_100": 100, "lut_prompts_200": 200}.get(alias, 10)
                self.assertEqual(params["calibration_prompt_count"], 100)
                full_name = (
                    f"tau_cal_{params['lut_target']:.2f}__tau_reuse_{params['head_median_threshold']:.2f}"
                    f"__tau_dyn_{params['dynamic_target']:.2f}__tau_iou_{params['iou_threshold_percent'] / 100:.2f}"
                    f"__lut_prompts_{lut_count}__profiling_prompts_100"
                )
                self.assertEqual(directory, data / full_name)
                self.assertEqual(assets.asset_directory(full_name), directory)
                self.assertEqual(catalog[full_name], sha256(manifest).hexdigest())

    def test_paper_presets_and_whole_tile_pruning(self):
        for name, (fixed_heads, mean_budget, pruned_heads) in PAPER_PRESETS.items():
            with self.subTest(preset=name):
                directory = assets.asset_directory(name)
                bundle = assets.load_assets(name)
                self.assertEqual(bundle.eligible.shape, (5, 30, 12))
                self.assertEqual(bundle.eligible.sum(), fixed_heads)
                self.assertEqual(bundle.lut_pruned_heads.sum(), pruned_heads)
                self.assertFalse((bundle.lut_pruned_heads & ~bundle.eligible).any())
                self.assertEqual(bundle.budgets.shape, (5, 30, 12, 37))
                self.assertTrue((bundle.budgets[bundle.eligible] == 0).all())
                dynamic = bundle.budgets[~bundle.eligible]
                self.assertEqual(round(float(dynamic.mean()), 2), mean_budget)
                self.assertTrue(((dynamic >= 1) & (dynamic <= 148)).all())
                with np.load(directory / "parent_lut.npz", allow_pickle=False) as parent:
                    expected = parent["mask"]
                    if name in ("default", "lut_prompts_100", "lut_prompts_200"):
                        mean_tiles = {"default": 45.89, "lut_prompts_100": 48.19, "lut_prompts_200": 48.31}
                        self.assertEqual(round(float(parent["counts"].mean()), 2), mean_tiles[name])
                expected[..., 37:98] &= ~bundle.lut_pruned_heads[..., None, None]
                with np.load(directory / "derived_lut.npz", allow_pickle=False) as derived:
                    np.testing.assert_array_equal(derived["mask"], expected)
                    valid = np.array([128] * 36 + [72])
                    np.testing.assert_array_equal(derived["q_valid_tokens"], valid)
                    np.testing.assert_array_equal(derived["k_valid_tokens"], np.tile(valid, 4))
                np.testing.assert_array_equal(bundle.counts, expected.sum(axis=-1))
                self.assertFalse(bundle.runtime_token_mask.any())

    def test_unknown_preset(self):
        for value in ("../outside", "tau_dyn_1.00", None, []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Available presets:"):
                assets.load_assets(value)

    def test_loading_outside_checkout(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                self.assertEqual(assets.load_assets().lut.shape, (5, 30, 12, 37, 148))
            finally:
                os.chdir(original)

    def test_rejects_modified_bundle_member(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / assets.BUNDLED_ASSET_DIR.name
            shutil.copytree(assets.BUNDLED_ASSET_DIR, root)
            with (root / "budgets.npz").open("ab") as stream:
                stream.write(b"x")
            with patch.object(assets, "asset_directory", return_value=root):
                with self.assertRaisesRegex(ValueError, "checksum mismatch: budgets.npz"):
                    assets.load_assets()


if __name__ == "__main__":
    unittest.main()
