"""GPU regression for the released segmented attention path. No weights required."""

from types import SimpleNamespace
import unittest

import numpy as np

from sparse_attn.assets import load_assets
from sparse_attn.runtime import Plan

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


# Index native tokens directly. Every 37th tile has only 72 valid tokens.
_TOKEN = np.arange(18720)
_NATIVE_TILE = (_TOKEN // 4680) * 37 + (_TOKEN % 4680) // 128
_HEAD = np.arange(12)
# Each pair of tiles ties. A head-dependent rotation changes which pair is best.
_KEY_CODE = ((np.arange(148)[:, None] + 11 * _HEAD) % 148) // 2 - 36
_QUERY_SIGN = 1 - 2 * ((np.arange(37)[:, None] + _HEAD) % 2)


def _inputs(device):
    rng = torch.Generator(device=device).manual_seed(3421)
    shape = (1, 4680, 12, 128)
    q = torch.empty(shape, dtype=torch.bfloat16, device=device)
    # Opposite token pairs give exact zero tile means in all but channel 0,
    # while individual tokens still test the full 128-dimensional QK dot.
    pairs = torch.randint(-4, 5, (1, 2340, 12, 128), device=device, generator=rng)
    pairs = pairs.to(q.dtype) * 0.25
    q[:, ::2] = pairs
    q[:, 1::2] = -pairs
    q[0, :, :, 0] = torch.as_tensor(_QUERY_SIGN[np.arange(4680) // 128], device=device)

    segments = []
    start = 0
    # The third boundary cuts through the first 48 tokens of native tile 98.
    for length in (1973, 6440, 4022, 2759, 3526):
        end = start + length
        # K has a head stride and V has a token stride. Poison unused storage
        # so indexing a segment as contiguous cannot accidentally pass.
        k_storage = torch.full((1, length + 1, 24, 128), torch.nan, device=device, dtype=q.dtype)
        v_storage = torch.full((1, 2 * length, 12, 128), torch.nan, device=device, dtype=q.dtype)
        k = k_storage[:, 1:, ::2]
        v = v_storage[:, 1::2]
        k.normal_(generator=rng)
        v.normal_(generator=rng)
        code = _KEY_CODE[_NATIVE_TILE[start:end]] * 0.25
        k[0, :, :, 0] = torch.as_tensor(code, device=device)
        # Amplify the contribution of the part that a partial-token policy
        # would drop. A whole-tile LUT retains these values.
        first, stop = max(start, 12432), min(end, 12480)
        if first < stop:
            v[0, first - start:stop - start, :, 0] = 96
        segments.append((k, v))
        start = end
    return q, segments


def _reference_rank(head):
    # The valid-token weighted K center is constant across tiles for each
    # head. In this fixture centering and BF16 rounding preserve every distinct
    # score. Stable sorting breaks score ties in ascending tile-ID order.
    scores = _QUERY_SIGN[:, head, None] * _KEY_CODE[None, :, head]
    return np.argsort(-scores, axis=-1, kind="stable")


def _fp64_row(q, k, v, head, query, tile_ids):
    native_ids = np.flatnonzero(np.isin(_NATIVE_TILE, tile_ids))
    indices = torch.as_tensor(native_ids, device=q.device)
    keys = k[0, :, head].index_select(0, indices).double()
    values = v[0, :, head].index_select(0, indices).double()
    scores = (keys @ q[0, query, head].double()) * (128 ** -0.5)
    return torch.softmax(scores, dim=0) @ values


def _probe_layer(assets, phase):
    boundary = (assets.lut[phase] == 98).any(axis=-1)
    pruned_boundary = boundary & assets.lut_pruned_heads[phase, :, :, None]
    coverage = pruned_boundary.sum(axis=(1, 2))
    fixed = assets.eligible[phase] & ~assets.lut_pruned_heads[phase]
    candidates = np.flatnonzero((coverage > 0) & fixed.any(axis=1)
                                & (~assets.eligible[phase]).any(axis=1))
    layer = int(candidates[np.argmax(coverage[candidates])])
    head = int(np.argmax(pruned_boundary[layer].sum(axis=-1)))
    row = int(np.flatnonzero(pruned_boundary[layer, head])[0])
    return layer, head, row


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA PyTorch required")
class SegmentedAttentionTests(unittest.TestCase):
    def test_five_phase_ranks_and_fp64_attention(self):
        assets = load_assets()
        device = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode():
            q, segments = _inputs(device)
            self.assertTrue(all(not k.is_contiguous() and not v.is_contiguous() for k, v in segments))
            k = torch.cat([pair[0] for pair in segments], dim=1)
            v = torch.cat([pair[1] for pair in segments], dim=1)
            for phase in range(5):
                with self.subTest(phase=phase):
                    layer, boundary_head, boundary_row = _probe_layer(assets, phase)
                    plan = Plan(assets, phase, layer, device)
                    result = plan.run_context(q, SimpleNamespace(segments=segments))
                    self.assertEqual(plan.attention_calls, 1)
                    dynamic = np.flatnonzero(~assets.eligible[phase, layer])
                    expected_rank = np.stack([_reference_rank(head) for head in dynamic])
                    np.testing.assert_array_equal(plan.heads, dynamic)
                    np.testing.assert_array_equal(plan.selector.rank.cpu().numpy(), expected_rank)

                    fixed = np.flatnonzero(assets.eligible[phase, layer]
                                           & ~assets.lut_pruned_heads[phase, layer])
                    probes = [(dynamic[0], 0), (dynamic[0], 18 * 128 + 3),
                              (dynamic[0], 4679), (fixed[0], 4679),
                              (boundary_head, boundary_row * 128 + 63)]
                    for head, query in probes:
                        row = query // 128
                        if assets.eligible[phase, layer, head]:
                            count = assets.counts[phase, layer, head, row]
                            ids = assets.lut[phase, layer, head, row, :count]
                        else:
                            count = assets.budgets[phase, layer, head, row]
                            ids = _reference_rank(head)[row, :count]
                        if head == boundary_head:
                            self.assertIn(98, ids)
                        reference = _fp64_row(q, k, v, head, query, ids)
                        actual = result[0, query, head].double()
                        relative_l2 = torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference)
                        self.assertLess(relative_l2.item(), 0.015, f"layer={layer} head={head} query={query}")


if __name__ == "__main__":
    unittest.main()
