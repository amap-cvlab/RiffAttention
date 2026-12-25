"""Check native dense self- and cross-attention against explicit softmax attention."""
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA PyTorch required")
class DenseAttentionTests(unittest.TestCase):
    def test_dense_prefix_and_cached_text_context(self):
        from wan.modules.causal_model import CausalWanSelfAttention
        from wan.modules.model import WanT2VCrossAttention

        heads, dim = 2, 64
        channels = heads * dim
        rng = torch.Generator(device="cuda").manual_seed(183)
        options = dict(device="cuda", dtype=torch.bfloat16)
        x = torch.randn(1, 21, channels, generator=rng, **options) * 0.5
        context = torch.randn(1, 9, channels, generator=rng, **options)

        def reference(keys):
            q = x.double().reshape(1, -1, heads, dim).transpose(1, 2)
            k = keys.double().reshape(1, -1, heads, dim).transpose(1, 2)
            scores = (q @ k.transpose(-1, -2)) * dim ** -0.5
            return (scores.softmax(dim=-1) @ k).transpose(1, 2).reshape_as(x).to(x.dtype)

        with torch.inference_mode():
            prefix = CausalWanSelfAttention(channels, heads, qk_norm=False).to(**options)
            cross = WanT2VCrossAttention(channels, heads, qk_norm=False).to(**options)
            for module in (prefix, cross):
                for projection in (module.q, module.k, module.v, module.o):
                    projection.weight.copy_(torch.eye(channels, **options))
                    projection.bias.zero_()
            # Identity rotations and projections leave the reference Q/K/V equal to the inputs.
            freqs = torch.ones((8, dim // 2), device="cuda", dtype=torch.complex64)
            cache = dict(k=torch.zeros(1, 21, heads, dim, **options),
                         v=torch.zeros(1, 21, heads, dim, **options),
                         global_end_index=torch.tensor([0]), local_end_index=torch.tensor([0]))
            actual, _ = prefix(x, torch.tensor([21]), torch.tensor([[1, 3, 7]]),
                               freqs, block_mask=None, kv_cache=cache)
            torch.testing.assert_close(actual, reference(x), atol=0.004, rtol=0.01)

            text_cache = {"is_init": False}
            text = cross(x, context, context_lens=None, crossattn_cache=text_cache)
            torch.testing.assert_close(text, reference(context), atol=0.004, rtol=0.01)
            reused = cross(x, torch.zeros_like(context), context_lens=None, crossattn_cache=text_cache)
            torch.testing.assert_close(reused, text, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                cross(x, context, context_lens=torch.tensor([8], device="cuda"))
            self.assertEqual(prefix.fa2.calls, 1)
            self.assertEqual(cross.fa2.calls, 2)
