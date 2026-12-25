from contextlib import redirect_stdout
from io import StringIO
import unittest

from sparse_attn.profile_output import print_profile


def metric(total, calls, exclusive):
    return {"total_ms": total, "exclusive_ms": exclusive, "mean_ms": total / calls, "calls": calls}


class ProfileOutputTests(unittest.TestCase):
    def test_clean_reports_only_print_the_measured_boundary(self):
        for mode, label in (("diffusion", "Diffusion loop time"), ("e2e", "End-to-end inference time")):
            with self.subTest(mode=mode):
                output = StringIO()
                with redirect_stdout(output):
                    print_profile(mode, {"seconds": 1.25})
                self.assertEqual(output.getvalue().split(), [*label.split(), "1,250.00", "ms"])

    def test_detailed_rows_use_the_right_denominators_and_numeric_order(self):
        report = {
            "seconds": 1.5,
            "components": {"inference": metric(1000, 1, 20), "temporal_loop": metric(800, 1, 80),
                           "kv_gather": metric(100, 20, 100)},
            "blocks": {"10": {"temporal_block": metric(320, 1, 15)},
                       "2": {"temporal_block": metric(160, 1, 5)}},
            "phases": {"4": {"generator": metric(80, 2, 8)}, "0": {"generator": metric(240, 2, 16)}},
            "layers": {"1": {"transformer_layer": metric(120, 6, 35)}},
        }
        output = StringIO()
        with redirect_stdout(output):
            print_profile("detailed", report)
        lines = [" ".join(line.split()) for line in output.getvalue().splitlines()]
        self.assertIn("Profiled inference wall time 1,500.00 ms", lines)
        self.assertIn("Inference CUDA event span 1,000.00 ms", lines)
        self.assertLess(lines.index("2 160.00 5.00 20.0% 1 160.000"),
                        lines.index("10 320.00 15.00 40.0% 1 320.000"))
        self.assertIn("Denoise 0 240.00 16.00 30.0% 2 120.000", lines)
        self.assertIn("Cache update 80.00 8.00 10.0% 2 40.000", lines)
        self.assertIn("1 120.00 35.00 15.0% 6 20.000", lines)
        self.assertIn("kv_gather 100.00 100.00 10.0% 20 5.000", lines)
