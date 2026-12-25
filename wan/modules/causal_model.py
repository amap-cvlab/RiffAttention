# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Modified for single-GPU, LUT-routed LongLive inference.
from dataclasses import dataclass

from wan.modules.attention import FlashAttention2
from wan.modules.model import (
    WanRMSNorm,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    sinusoidal_embedding_1d
)
from wan.modules.rope_triton import rope_apply_triton, split_rope_freqs
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch
import math


@dataclass
class KVContext:
    """Ordered, zero-copy K/V segments consumed by one attention call."""

    segments: list
    frame_seqlen: int

    @property
    def length(self):
        return sum(k.shape[1] for k, _ in self.segments)


def materialize_dense_kv(context):
    """Materialize an ordered KVContext for dense prefix attention."""
    if not context.segments:
        raise ValueError("cannot materialize an empty KV context")
    if len(context.segments) == 1:
        return context.segments[0]
    return (
        torch.cat([k for k, _ in context.segments], dim=1),
        torch.cat([v for _, v in context.segments], dim=1),
    )


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6,
                 kv_cache_impl="staged"):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        if kv_cache_impl not in ("legacy", "staged"):
            raise ValueError(
                "kv_cache_impl must be either 'legacy' or 'staged', got "
                f"{kv_cache_impl!r}")
        self.kv_cache_impl = kv_cache_impl
        # Support list/tuple local_attn_size by converting to list first (handles OmegaConf ListConfig)
        if not isinstance(local_attn_size, int) and hasattr(local_attn_size, "__iter__"):
            values = list(local_attn_size)
        else:
            values = [int(local_attn_size)]
        non_neg_vals = [int(v) for v in values if int(v) != -1]
        max_local = max(non_neg_vals) if len(non_neg_vals) > 0 else -1
        self.max_attention_size = 32760 if max_local == -1 else max_local * 1560
        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.fa2 = FlashAttention2()
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def _kv_indices(self,
                    kv_cache,
                    current_start,
                    num_new_tokens,
                    frame_seqlen,
                    sink_recache_after_switch=False):
        """Compute the legacy cache coordinates without mutating the cache."""
        current_end = current_start + num_new_tokens
        sink_tokens = self.sink_size * frame_seqlen
        kv_cache_size = kv_cache["k"].shape[1]
        global_end_index = kv_cache["global_end_index"].item()
        previous_local_end = kv_cache["local_end_index"].item()
        is_recompute = current_end <= global_end_index and current_start > 0

        should_roll = (
            self.local_attn_size != -1
            and current_end > global_end_index
            and num_new_tokens + previous_local_end > kv_cache_size
        )
        if should_roll:
            action = "roll_and_insert"
            num_evicted_tokens = (
                num_new_tokens + previous_local_end - kv_cache_size)
            num_rolled_tokens = (
                previous_local_end - num_evicted_tokens - sink_tokens)
            local_end_index = (
                previous_local_end + current_end - global_end_index
                - num_evicted_tokens)
        else:
            action = "direct_insert"
            num_evicted_tokens = 0
            num_rolled_tokens = 0
            local_end_index = (
                previous_local_end + current_end - global_end_index)

        local_start_index = local_end_index - num_new_tokens
        write_start_index = (
            max(local_start_index, sink_tokens)
            if is_recompute else local_start_index)
        # A roll only occurs while advancing the frontier, so is_recompute is
        # false and this assignment is a no-op for that branch.
        if sink_recache_after_switch:
            write_start_index = local_start_index
        roped_offset = max(0, write_start_index - local_start_index)
        write_len = max(0, local_end_index - write_start_index)

        return {
            "action": action,
            "sink_tokens": sink_tokens,
            "num_rolled_tokens": num_rolled_tokens,
            "num_evicted_tokens": num_evicted_tokens,
            "local_start_index": local_start_index,
            "local_end_index": local_end_index,
            "write_start_index": write_start_index,
            "write_end_index": local_end_index,
            "roped_offset": roped_offset,
            "write_len": write_len,
            "current_end": current_end,
            "is_recompute": is_recompute,
        }

    def _kv_window(self, local_end_index, sink_tokens):
        """Return the ordered post-update ranges read by legacy attention."""
        if sink_tokens > 0:
            ranges = [(0, sink_tokens)]
            local_budget = self.max_attention_size - sink_tokens
            if local_budget > 0:
                ranges.append((
                    max(sink_tokens, local_end_index - local_budget),
                    local_end_index,
                ))
            return ranges
        return [(
            max(0, local_end_index - self.max_attention_size),
            local_end_index,
        )]

    @staticmethod
    def _kv_segments(cache_k, cache_v, cur_k, cur_v, lo, hi, idx):
        """Map a post-roll range to read-only cache and staged-current views."""
        if hi <= lo:
            return []

        # _kv_window never lets a single range cross the sink boundary.
        offset = 0 if lo < idx["sink_tokens"] else idx["num_evicted_tokens"]
        write_start = idx["write_start_index"]
        write_end = write_start + idx["write_len"]
        mid_lo = min(hi, max(lo, write_start))
        mid_hi = min(hi, max(lo, write_end))
        segments = []

        if mid_lo > lo:
            segments.append((
                cache_k[:, lo + offset:mid_lo + offset],
                cache_v[:, lo + offset:mid_lo + offset],
            ))
        if mid_hi > mid_lo:
            lead = idx["roped_offset"] + mid_lo - write_start
            span = mid_hi - mid_lo
            segments.append((
                cur_k[:, lead:lead + span],
                cur_v[:, lead:lead + span],
            ))
        if hi > mid_hi:
            segments.append((
                cache_k[:, mid_hi + offset:hi + offset],
                cache_v[:, mid_hi + offset:hi + offset],
            ))
        return segments

    @staticmethod
    def _staged_applies(idx):
        """Whether post-roll indices can be represented by cache views."""
        if idx["action"] != "roll_and_insert":
            return True
        return (
            idx["write_start_index"]
            <= idx["sink_tokens"] + idx["num_rolled_tokens"]
        )

    def _build_kv_context(self,
                          kv_cache,
                          cur_k,
                          cur_v,
                          window_ranges,
                          idx,
                          frame_seqlen):
        segments = []
        for lo, hi in window_ranges:
            segments.extend(self._kv_segments(
                kv_cache["k"],
                kv_cache["v"],
                cur_k,
                cur_v,
                lo,
                hi,
                idx,
            ))
        return KVContext(segments=segments, frame_seqlen=frame_seqlen)

    def _build_kv_legacy(self,
                         kv_cache,
                         cur_k,
                         cur_v,
                         window_ranges,
                         idx):
        """Reference clone/roll/insert implementation used for A/B checks."""
        temp_k = kv_cache["k"].clone()
        temp_v = kv_cache["v"].clone()

        if idx["action"] == "roll_and_insert":
            sink_tokens = idx["sink_tokens"]
            num_rolled_tokens = idx["num_rolled_tokens"]
            num_evicted_tokens = idx["num_evicted_tokens"]
            temp_k[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                temp_k[:, sink_tokens + num_evicted_tokens:
                       sink_tokens + num_evicted_tokens
                       + num_rolled_tokens].clone()
            temp_v[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                temp_v[:, sink_tokens + num_evicted_tokens:
                       sink_tokens + num_evicted_tokens
                       + num_rolled_tokens].clone()

        if idx["write_len"] > 0:
            write_start = idx["write_start_index"]
            write_end = idx["write_end_index"]
            roped_offset = idx["roped_offset"]
            write_len = idx["write_len"]
            temp_k[:, write_start:write_end] = \
                cur_k[:, roped_offset:roped_offset + write_len]
            temp_v[:, write_start:write_end] = \
                cur_v[:, roped_offset:roped_offset + write_len]

        window_parts = [
            (temp_k[:, lo:hi], temp_v[:, lo:hi])
            for lo, hi in window_ranges
        ]
        if len(window_parts) == 1:
            return window_parts[0]
        return (
            torch.cat([part[0] for part in window_parts], dim=1),
            torch.cat([part[1] for part in window_parts], dim=1),
        )

    _materialize_dense_kv = staticmethod(materialize_dense_kv)

    def _project_qkv(self, x):
        shape = (*x.shape[:2], self.num_heads, self.head_dim)
        q = self.norm_q(self.q(x)).view(*shape)
        k = self.norm_k(self.k(x)).view(*shape)
        v = self.v(x).view(*shape)
        return q, k, v

    def _apply_rope(self, q, k, v, grid_sizes, freqs, current_start_frame):
        # q and k share every kernel argument, so rope both in one launch.
        roped = rope_apply_triton(
            torch.cat([q, k], dim=0), grid_sizes, freqs,
            start_frame=current_start_frame)
        roped_query, roped_key = torch.chunk(roped, chunks=2, dim=0)
        roped_query = roped_query.type_as(v)
        roped_key = roped_key.type_as(v)
        return roped_query, roped_key

    def _prepare_kv(self, kv_cache, roped_key, v, current_start, frame_seqlen,
                    sink_recache_after_switch, *, dense):
        num_new_tokens = roped_key.shape[1]
        idx = self._kv_indices(
            kv_cache,
            current_start,
            num_new_tokens,
            frame_seqlen,
            sink_recache_after_switch=sink_recache_after_switch,
        )
        current_end = idx["current_end"]
        sink_tokens = idx["sink_tokens"]
        local_end_index = idx["local_end_index"]
        roped_offset = idx["roped_offset"]
        write_len = idx["write_len"]
        window_ranges = self._kv_window(local_end_index, sink_tokens)
        cache_update_info = dict(idx)
        cache_update_info.update({
            "new_k": roped_key[:, roped_offset:roped_offset + write_len],
            "new_v": v[:, roped_offset:roped_offset + write_len],
        })

        kv_context = None
        k_cat = v_cat = None
        if self.kv_cache_impl == "staged" and self._staged_applies(idx):
            kv_context = self._build_kv_context(
                kv_cache,
                roped_key,
                v,
                window_ranges,
                idx,
                frame_seqlen,
            )
            if dense:
                k_cat, v_cat = self._materialize_dense_kv(kv_context)
        else:
            k_cat, v_cat = self._build_kv_legacy(
                kv_cache,
                roped_key,
                v,
                window_ranges,
                idx,
            )
        return kv_context, k_cat, v_cat, (current_end, local_end_index, cache_update_info)

    def _attend_context(self, query, kv_context, k, v, frame_seqlen, sparse_plan):
        if sparse_plan is None:
            return self.fa2(query, k, v)
        if frame_seqlen != 1560:
            raise ValueError("Tile-aligned attention expects 1560 spatial tokens per frame")
        if kv_context is not None:
            return sparse_plan.run_context(query, kv_context)
        return sparse_plan(query, k, v)

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
        attention_controller=None,
        layer_index=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(RopeFreqs): Rope tables, see wan.modules.rope_triton
            block_mask (BlockMask)
        """
        q, k, v = self._project_qkv(x)
        if kv_cache is None:
            raise ValueError('LongLive inference requires a KV cache')
        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        query, key = self._apply_rope(
            q, k, v, grid_sizes, freqs, current_start // frame_seqlen)
        sparse_plan = attention_controller.plan_for_layer(layer_index) if attention_controller is not None else None
        kv_context, k_cat, v_cat, update = self._prepare_kv(
            kv_cache, key, v, current_start, frame_seqlen, sink_recache_after_switch,
            dense=sparse_plan is None)
        x = self._attend_context(query, kv_context, k_cat, v_cat, frame_seqlen, sparse_plan)
        return self.o(x.flatten(2)), update


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 kv_cache_impl="staged"):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(
            dim, num_heads, local_attn_size, sink_size, qk_norm, eps,
            kv_cache_impl=kv_cache_impl)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)


    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
        attention_controller=None,
        layer_index=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(RopeFreqs): Rope tables, see wan.modules.rope_triton
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        # self-attention
        self_attn_result = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start, sink_recache_after_switch,
            attention_controller=attention_controller, layer_index=layer_index)

        if kv_cache is not None:
            y, cache_update_info = self_attn_result
        else:
            y = self_attn_result
            cache_update_info = None

        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
            x = x + self.cross_attn(self.norm3(x), context,
                                    context_lens, crossattn_cache=crossattn_cache)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
            )
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)

        if cache_update_info is not None:
            # cache_update_info is already in the format (current_end, local_end_index, cache_update_info)
            return x, cache_update_info
        else:
            return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan causal text-to-video inference backbone.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 token_order='raster',
                 kv_cache_impl="staged"):
        """Construct the LongLive 1.3B raster-order, causal text-to-video backbone."""
        super().__init__()
        if model_type != 't2v' or token_order != 'raster':
            raise ValueError('Expected a raster-order text-to-video checkpoint')
        self.model_type = model_type
        self.attention_controller = None
        if kv_cache_impl not in ('legacy', 'staged'):
            raise ValueError(
                "kv_cache_impl must be either 'legacy' or 'staged', got "
                f"{kv_cache_impl!r}")
        self.kv_cache_impl = kv_cache_impl

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps,
                                    kv_cache_impl=kv_cache_impl)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False
        self.block_mask = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

        self._rope_freqs_cache = {}

    def _get_rope_freqs(self, device):
        r"""The three per-axis views of self.freqs that rope_apply_triton reads.

        Splitting self.freqs and taking view_as_real costs three small copies; the
        result never changes, so it is cached instead of rebuilt on every one of
        the num_layers calls per denoising step.
        """
        key = str(device)
        split = self._rope_freqs_cache.get(key)
        if split is None:
            split = split_rope_freqs(self.freqs.to(device))
            self._rope_freqs_cache[key] = split
        return split

    def _apply_cache_updates(self, kv_cache, cache_update_infos):
        """
        Applies cache updates collected from multiple blocks.
        Args:
            kv_cache: List of cache dictionaries for each block
            cache_update_infos: List of (block_index, cache_update_info) tuples
        """
        for block_index, (current_end, local_end_index, update_info) in cache_update_infos:
            if update_info is not None:
                cache = kv_cache[block_index]

                if update_info["action"] == "roll_and_insert":
                    # Apply rolling update
                    sink_tokens = update_info["sink_tokens"]
                    num_rolled_tokens = update_info["num_rolled_tokens"]
                    num_evicted_tokens = update_info["num_evicted_tokens"]
                    local_start_index = update_info["local_start_index"]
                    local_end_index = update_info["local_end_index"]
                    write_start_index = update_info.get("write_start_index", local_start_index)
                    write_end_index = update_info.get("write_end_index", local_end_index)
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]

                    # Perform the rolling operation
                    cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                    # Insert new key/value
                    if write_end_index > write_start_index and new_k.shape[1] == (write_end_index - write_start_index):
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v

                elif update_info["action"] == "direct_insert":
                    # Direct insert
                    local_start_index = update_info["local_start_index"]
                    local_end_index = update_info["local_end_index"]
                    write_start_index = update_info.get("write_start_index", local_start_index)
                    write_end_index = update_info.get("write_end_index", local_end_index)
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]

                    # Insert new key/value
                    if write_end_index > write_start_index and new_k.shape[1] == (write_end_index - write_start_index):
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v

            # Update indices: do not roll back pointers during recomputation
            is_recompute = False if update_info is None else update_info.get("is_recompute", False)
            if not is_recompute:
                kv_cache[block_index]["global_end_index"].fill_(current_end)
                kv_cache[block_index]["local_end_index"].fill_(local_end_index)

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int | None = None,
        sink_recache_after_switch=False
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if kv_cache is None or crossattn_cache is None:
            raise ValueError('Expected self- and cross-attention caches')
        controller = self.attention_controller
        if controller is not None:
            controller.start_forward(current_start)
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        x, grid_sizes, seq_lens, e, e0, context = self._embed(x, t, context, seq_len)
        context_lens = None
        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self._get_rope_freqs(device),
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask,
            sink_recache_after_switch=sink_recache_after_switch,
        )

        cache_update_infos = []
        for block_index, block in enumerate(self.blocks):
            kwargs.update(
                {
                    "kv_cache": kv_cache[block_index],
                    "crossattn_cache": crossattn_cache[block_index],
                    "current_start": current_start,
                    "cache_start": cache_start
                }
            )
            result = block(x, attention_controller=controller, layer_index=block_index, **kwargs)
            x, update = result
            cache_update_infos.append((block_index, update))
        # After all blocks are processed, apply cache updates in a single pass
        if kv_cache is not None and cache_update_infos:
            self._apply_cache_updates(kv_cache, cache_update_infos)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _embed(self, x, t, context, seq_len):
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        assert (grid_sizes == grid_sizes[0]).all(), \
            f"samples in a batch must share one grid, got {grid_sizes.tolist()}"
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        # time embeddings
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # context
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))
        return x, grid_sizes, seq_lens, e, e0, context

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
