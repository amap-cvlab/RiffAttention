# SPDX-License-Identifier: Apache-2.0
# Adapted from Forcing-KV, based on Dummy Forcing.
# Modified for raster-order processing in RiffAttention's dense LongLive calibration.
"""Triton 3D RoPE for the causal Wan backbone.

One program per (batch, token, head): the grid position is recovered from the
sequence index, the three per-axis frequency tables are read by index arithmetic,
and the complex multiply happens in registers. That avoids materialising the
[L, 1, C] frequency tensor the torch implementation builds with expand + cat +
reshape on every layer, and avoids its float64 round trip.

Tokens use raster order within each frame, with the column index varying fastest.

Ported from Forcing-KV (wan/modules/rope_triton.py).
"""
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class RopeFreqs(NamedTuple):
    r"""The rope table in the two forms the backbone needs.

    f0/f1/f2 are the flat float32 tables the kernel indexes. view_as_real on a
    split of the complex table is not contiguous, so reshape(-1) copies; that copy
    is what makes the kernel's index arithmetic valid. Nothing here ever changes,
    so callers are expected to build it once and keep it.
    """
    table: torch.Tensor  # the original complex table, for the torch implementations
    f0: torch.Tensor  # [max_seq_len * c0 * 2], frame axis
    f1: torch.Tensor  # [max_seq_len * c1 * 2], row axis
    f2: torch.Tensor  # [max_seq_len * c2 * 2], column axis
    c0: int
    c1: int
    c2: int


def split_rope_freqs(freqs):
    r"""Split the complex rope table into the three flat tables the kernel reads.

    Args:
        freqs (Tensor): complex [max_seq_len, head_dim // 2], as built by rope_params.
    """
    c_half = freqs.shape[1]
    c0 = c_half - 2 * (c_half // 3)
    c1 = c_half // 3
    c2 = c_half // 3
    parts = freqs.to(torch.complex64).split([c0, c1, c2], dim=1)
    tables = [torch.view_as_real(p).reshape(-1).contiguous() for p in parts]
    return RopeFreqs(freqs, *tables, c0=c0, c1=c1, c2=c2)


@triton.jit
def rope_apply_kernel(
        x_ptr, freqs0_ptr, freqs1_ptr, freqs2_ptr, output_ptr,
        start_frame,
        stride_xb, stride_xl, stride_xh,
        stride_ob, stride_ol, stride_oh,
        c0: tl.constexpr, c1: tl.constexpr, c2: tl.constexpr,
        hw: tl.constexpr, w: tl.constexpr, c_half: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_h = tl.program_id(2)

    frame_idx = pid_l // hw
    hw_idx = pid_l % hw
    h_idx = hw_idx // w
    w_idx = hw_idx % w

    for c_start in range(0, c_half, BLOCK_SIZE):
        offsets = c_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < c_half

        x_offset = pid_b * stride_xb + pid_l * stride_xl + pid_h * stride_xh + offsets * 2
        x_real = tl.load(x_ptr + x_offset, mask=mask, other=0.0)
        x_imag = tl.load(x_ptr + x_offset + 1, mask=mask, other=0.0)

        in_c0 = offsets < c0
        in_c1 = (offsets >= c0) & (offsets < c0 + c1)
        in_c2 = offsets >= c0 + c1

        freq_idx_0 = (start_frame + frame_idx) * c0 * 2 + offsets * 2
        freq_idx_1 = h_idx * c1 * 2 + (offsets - c0) * 2
        freq_idx_2 = w_idx * c2 * 2 + (offsets - c0 - c1) * 2

        # Identity rotation (1 + 0j) outside each segment, so the wheres below are
        # safe for the lanes a segment does not own.
        f_real_0 = tl.load(freqs0_ptr + freq_idx_0, mask=in_c0, other=1.0)
        f_imag_0 = tl.load(freqs0_ptr + freq_idx_0 + 1, mask=in_c0, other=0.0)

        f_real_1 = tl.load(freqs1_ptr + freq_idx_1, mask=in_c1, other=1.0)
        f_imag_1 = tl.load(freqs1_ptr + freq_idx_1 + 1, mask=in_c1, other=0.0)

        f_real_2 = tl.load(freqs2_ptr + freq_idx_2, mask=in_c2, other=1.0)
        f_imag_2 = tl.load(freqs2_ptr + freq_idx_2 + 1, mask=in_c2, other=0.0)

        freq_real = tl.where(in_c0, f_real_0, tl.where(in_c1, f_real_1, f_real_2))
        freq_imag = tl.where(in_c0, f_imag_0, tl.where(in_c1, f_imag_1, f_imag_2))

        out_real = x_real * freq_real - x_imag * freq_imag
        out_imag = x_real * freq_imag + x_imag * freq_real

        out_offset = pid_b * stride_ob + pid_l * stride_ol + pid_h * stride_oh + offsets * 2
        tl.store(output_ptr + out_offset, out_real, mask=mask)
        tl.store(output_ptr + out_offset + 1, out_imag, mask=mask)


def rope_apply_triton(x, grid_sizes, freqs, start_frame=0):
    r"""Apply 3D rope to [B, L, num_heads, head_dim].

    Args:
        x (Tensor): Shape [B, L, num_heads, head_dim], last dim contiguous. Pass
            torch.cat([q, k], dim=0) to rope both in a single launch.
        grid_sizes (Tensor): Shape [B, 3] holding (F, H, W); only H and W are read.
        freqs (RopeFreqs or Tensor): the cached split tables, or the raw complex
            table (split on the fly, which costs three small copies).
        start_frame (int): index of the first frame of x in the full sequence.

    Returns:
        Tensor: same shape and dtype as x.
    """
    B, L, num_heads, C = x.shape
    assert x.stride(-1) == 1, \
        "rope_apply_triton indexes the head dimension directly, so it must be contiguous"
    assert L <= 65535, \
        f"L={L} exceeds the CUDA grid limit on the token axis (65535)"

    if not isinstance(freqs, RopeFreqs):
        freqs = split_rope_freqs(freqs)
    c_half = C // 2
    assert freqs.c0 + freqs.c1 + freqs.c2 == c_half, \
        f"rope table covers {freqs.c0 + freqs.c1 + freqs.c2} of {c_half} complex channels"

    h, w = int(grid_sizes[0][1]), int(grid_sizes[0][2])
    hw = h * w
    assert L % hw == 0, f"L={L} is not a whole number of {hw}-token frames"

    output = torch.empty_like(x)
    rope_apply_kernel[(B, L, num_heads)](
        x, freqs.f0, freqs.f1, freqs.f2, output,
        start_frame,
        x.stride(0), x.stride(1), x.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        c0=freqs.c0, c1=freqs.c1, c2=freqs.c2,
        hw=hw, w=w, c_half=c_half,
        BLOCK_SIZE=min(64, triton.next_power_of_2(c_half)),
    )
    return output
