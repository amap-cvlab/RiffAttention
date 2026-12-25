"""Verify LongLive's per-layer schedule without loading checkpoints or CUDA kernels."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sparse_attn.runtime import Controller


class GeneratorRoutingTests(unittest.TestCase):
    def test_dense_prefix_sparse_fourth_block_and_cross_attention(self):
        def attention():
            return SimpleNamespace(fa2=SimpleNamespace(calls=0))

        layers = [SimpleNamespace(self_attn=attention(), cross_attn=attention()) for _ in range(30)]
        model = SimpleNamespace(blocks=layers, attention_controller=None)
        pipeline = SimpleNamespace(generator=SimpleNamespace(model=model))
        with patch("sparse_attn.runtime.Workspace"), patch("sparse_attn.runtime.Plan",
                side_effect=lambda *args, **kwargs: SimpleNamespace(attention_calls=0)):
            controller = Controller(pipeline, assets=None, blocks=4)
        self.addCleanup(controller.close)

        for block in range(4):
            for phase in range(5):
                controller.start_forward(block * 4680)
                for layer, module in enumerate(layers):
                    plan = controller.plan_for_layer(layer)
                    if block < 3:
                        self.assertIsNone(plan)
                        module.self_attn.fa2.calls += 1
                    else:
                        self.assertIs(plan, controller.plans[phase, layer])
                        plan.attention_calls += 1
                    module.cross_attn.fa2.calls += 1

        report = controller.validate()
        self.assertEqual(report["dense_attention_calls"], 450)
        self.assertEqual(report["sparse_attention_calls"], 150)
        self.assertEqual(report["sparse_cache_attention_calls"], 30)
        self.assertEqual(report["cross_attention_calls"], 600)
        self.assertEqual(report["fa2_calls_by_layer"], {"dense_self": [15] * 30, "cross": [20] * 30})

        # Equal totals can hide a bypassed layer and a duplicate call in another.
        layers[0].cross_attn.fa2.calls -= 1
        layers[1].cross_attn.fa2.calls += 1
        with self.assertRaises(RuntimeError):
            controller.validate()
        controller.begin()
        self.assertTrue(all(layer.self_attn.fa2.calls == layer.cross_attn.fa2.calls == 0 for layer in layers))
        self.assertTrue(all(plan.attention_calls == 0 for plan in controller.plans.values()))
