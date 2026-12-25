# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modified for the fixed-length, non-causal FA2 calls used by LongLive inference.
"""FlashAttention-2 for native BLHD tensors, including normalized FP32 Q/K."""
import torch
from torch import nn


class FlashAttention2(nn.Module):
    """Fixed-length, non-causal FA2. Each attention layer counts its own calls."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, q, k, v, k_lens=None):
        from flash_attn.flash_attn_interface import flash_attn_func

        if k_lens is not None:
            raise ValueError("The LongLive FA2 route requires fixed-length context")
        out_dtype = q.dtype
        half_dtypes = (torch.float16, torch.bfloat16)
        q = q if q.dtype in half_dtypes else q.to(torch.bfloat16)
        k = k if k.dtype in half_dtypes else k.to(torch.bfloat16)
        v = v if v.dtype in half_dtypes else v.to(torch.bfloat16)
        output = flash_attn_func(q.to(v.dtype), k.to(v.dtype), v, dropout_p=0.0,
                                 softmax_scale=None, causal=False, return_attn_probs=False)
        if isinstance(output, tuple):
            raise RuntimeError("Expected a single FlashAttention-2 output tensor")
        output = output.to(out_dtype)
        self.calls += 1
        return output
