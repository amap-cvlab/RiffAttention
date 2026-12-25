"""A single full-window capture with analytically known mass and rank."""
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA PyTorch required")
class ObservationTests(unittest.TestCase):
    def test_uniform_attention_respects_each_tail_and_ties_follow_tile_ids(self):
        from calibration.kernels import selector_rank, tile_mass

        q = torch.zeros((1, 4680, 12, 128), device="cuda", dtype=torch.bfloat16)
        k = q.repeat(1, 4, 1, 1)
        mass = tile_mass(q, k)
        valid = torch.tensor(([128] * 36 + [72]) * 4, device=q.device)
        expected = (valid.float() / 18720).expand_as(mass)
        torch.testing.assert_close(mass, expected, rtol=2e-6, atol=1e-9)

        ranks = selector_rank(q, k)
        ordered = torch.arange(148, device=q.device, dtype=torch.uint8).expand_as(ranks)
        self.assertTrue(torch.equal(ranks, ordered))
