# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modified for the native FlashAttention-2 path used by the dense LongLive teacher.
import torch
from torch import nn


class FlashAttention2(nn.Module):
    """Dense, non-causal FA2 varlen attention with uniform sequence lengths."""

    def forward(self, q, k, v, k_lens=None):
        from flash_attn import flash_attn_varlen_func

        if k_lens is not None:
            raise ValueError("The teacher expects fixed-length padded text conditioning")
        batch, q_len = q.shape[:2]
        k_len = k.shape[1]
        out_dtype = q.dtype
        # Wan projects in model precision and permits FP32 normalization.
        dtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        offsets = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
        output = flash_attn_varlen_func(
            q=q.flatten(0, 1).to(dtype),
            k=k.flatten(0, 1).to(dtype),
            v=v.flatten(0, 1).to(dtype),
            cu_seqlens_q=offsets * q_len,
            cu_seqlens_k=offsets * k_len,
            max_seqlen_q=q_len,
            max_seqlen_k=k_len,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            deterministic=False,
        )
        return output.unflatten(0, (batch, q_len)).to(out_dtype)
