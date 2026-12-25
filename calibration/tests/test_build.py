from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from calibration.build import accumulate_observation, observe_rollout
from calibration.build_math import minimum_budget
from calibration.config import parse_config


class CalibrationTests(TestCase):
    def test_custom_prompt_prefix_override(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.txt"
            path.write_text("first\n\nsecond\n", encoding="utf-8")
            short = parse_config(["--calibration-prompt-file", str(path),
                                  "--profiling-prompt-file", str(path), "--profiling-prompt-limit", "1"])
        self.assertEqual(short.profiling, ["first"])
        self.assertEqual(short.calibration, ["first", "second"])
        self.assertEqual(short.prompt_set, "custom")
        self.assertFalse(short.published_recipe)

    def test_coverage_across_chunks_and_rank_prefix_across_prompts(self):
        mask = np.array([[[False, True, False, False]]])
        mass1 = np.array([[[0.0, 0.5, 0.5, 0.0]]], dtype=np.float32)
        mass2 = np.array([[[0.0, 0.25, 0.75, 0.0]]], dtype=np.float32)
        ranks = np.array([[[2, 1, 0, 3]]], dtype=np.uint8)
        prefix = np.zeros(mask.shape, dtype=np.float64)
        first = np.full(1, np.inf)
        second = np.full(1, np.inf)
        accumulate_observation(mask, mass1, ranks, first, prefix)
        accumulate_observation(mask, mass2, ranks, second, prefix)
        np.testing.assert_array_equal(prefix, [[[1.25, 2, 2, 2]]])
        self.assertEqual(minimum_budget(prefix, 2, 0.7, 0).item(), 2)
        # A further chunk for the first prompt updates its worst coverage independently.
        accumulate_observation(mask, mass2, ranks, first, np.zeros_like(prefix))
        self.assertEqual(first.item(), 0.25)

    def test_incomplete_dense_phase_is_detected(self):
        class Incomplete:
            def rollout(self, prompt, *, seed, last_block, observer):
                observer(4, 0, 0, None, None, None)

        with self.assertRaisesRegex(RuntimeError, "expected 150"):
            observe_rollout(Incomplete(), "test", 0, 4, lambda *args: None)
