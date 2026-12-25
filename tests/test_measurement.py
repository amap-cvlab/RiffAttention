from __future__ import annotations
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from sparse_attn import measurement


class CleanTimingTests(unittest.TestCase):
    def test_sync_and_clock_boundaries_on_native_pipeline(self):
        source = Path(__file__).resolve().parents[1] / "pipeline" / "causal_inference.py"
        setup = ["text", "self-cache", "cross-cache", "window"]
        loop = ["block 0", "block 3"]
        decode = ["VAE", "normalize"]
        boundary = ["sync cuda:1", "clock"]
        expected = {
            "e2e": boundary + setup + loop + decode + boundary,
            "diffusion": setup + boundary + loop + boundary + decode,
        }
        for mode, timeline in expected.items():
            with self.subTest(mode=mode):
                events = []
                noise = SimpleNamespace(device="cuda:1", dtype="bf16", shape=(1, 6, 16, 60, 104))
                torch = SimpleNamespace(
                    nn=SimpleNamespace(Module=object), Tensor=object,
                    no_grad=lambda: (lambda fn: fn), zeros=Mock(return_value=Mock()),
                    cuda=SimpleNamespace(synchronize=lambda device: events.append(f"sync {device}")),
                )
                wrappers = SimpleNamespace(WanDiffusionWrapper=object, WanTextEncoder=object, WanVAEWrapper=object)
                modules = {"torch": torch, "utils.wan_wrapper": wrappers, "sparse_attn.profiling": None}
                clock_values = iter((11.0, 13.5))

                def clock():
                    events.append("clock")
                    return next(clock_values)

                with patch.dict(sys.modules, modules), patch.object(measurement, "perf_counter", clock):
                    namespace = {}
                    exec(compile(source.read_text(), str(source), "exec"), namespace)
                    inference = namespace["CausalInferencePipeline"].inference
                    pixel = MagicMock()
                    pixel.__mul__.return_value = pixel.__add__.return_value = pixel
                    pixel.clamp.side_effect = lambda *_: events.append("normalize") or pixel
                    pipeline = SimpleNamespace(
                        num_frame_per_block=3, local_attn_size=12, frame_seq_length=1560,
                        generator=SimpleNamespace(model=SimpleNamespace()),
                        text_encoder=lambda **_: events.append("text"),
                        _initialize_kv_cache=lambda **_: events.append("self-cache"),
                        _initialize_crossattn_cache=lambda **_: events.append("cross-cache"),
                        _set_all_modules_max_attention_size=lambda _: events.append("window"),
                        _denoise_block=lambda noise, cond, out, start, count: events.append(f"block {start}"),
                        vae=SimpleNamespace(decode_to_pixel=lambda *a, **k: events.append("VAE") or pixel),
                    )
                    pipeline.inference = Mock(side_effect=lambda **kwargs: inference(pipeline, **kwargs))
                    video, report = measurement.run_profiled_inference(
                        pipeline, None, 2, mode, noise=noise, text_prompts=["test"],
                    )
                pipeline.inference.assert_called_once()
                self.assertIs(video, pixel)
                self.assertEqual(events, timeline)
                self.assertEqual(report["seconds"], 2.5)
