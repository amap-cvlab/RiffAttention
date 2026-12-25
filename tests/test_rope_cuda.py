"""Compare LongLive's raster RoPE kernel with explicit frame, row and column rotations."""

import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA PyTorch required")
class RasterRopeTests(unittest.TestCase):
    def test_two_frames_at_nonzero_offset(self):
        from wan.modules.rope_triton import rope_apply_triton, split_rope_freqs

        device = torch.device("cuda")
        frames, height, width = 2, 30, 52
        start_frame = 7
        grid = torch.tensor([[frames, height, width]], device=device)
        # LongLive concatenates Q and K along the batch axis before rotating them.
        shape = (2, frames * height * width, 2, 128)
        rng = torch.Generator(device=device).manual_seed(217)
        samples = torch.randn(shape, device=device, generator=rng)
        positions = torch.arange(64, dtype=torch.float32, device=device)
        angles = positions[:, None] * torch.linspace(0.1, 1.3, 64, device=device)
        table = torch.polar(torch.ones_like(angles), angles)
        cached = split_rope_freqs(table)

        # Build each axis on its native grid before flattening in (frame, row, column) order.
        temporal = table[start_frame:start_frame + frames, None, None, :22]
        vertical = table[None, :height, None, 22:43]
        horizontal = table[None, None, :width, 43:64]
        rotations = torch.cat([axis.expand(frames, height, width, -1)
                               for axis in (temporal, vertical, horizontal)], dim=-1)
        rotations = rotations.reshape(1, frames * height * width, 1, 64).to(torch.complex128)

        for dtype, rtol, atol in ((torch.float32, 2e-6, 1e-6), (torch.bfloat16, 0.008, 1e-6)):
            with self.subTest(dtype=dtype):
                x = samples.to(dtype)
                values = torch.view_as_complex(x.double().reshape(*x.shape[:-1], 64, 2))
                expected = torch.view_as_real(values * rotations).flatten(-2).to(dtype)
                actual = rope_apply_triton(x, grid, cached, start_frame=start_frame)
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
