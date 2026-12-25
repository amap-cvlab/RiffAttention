"""LongLive calibration observations from a native dense self-attention call.

Q and K are the actual post-RoPE tensors. K contains the four logical chunks
in cache order (sink, history, history, current), without inter-chunk padding.
The observers leave the dense forward, its cache and its random state untouched.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


CHUNK_TOKENS = 4680
WINDOW_CHUNKS = 4
TILE = 128
TILES_PER_CHUNK = 37
KEY_TILES = WINDOW_CHUNKS * TILES_PER_CHUNK
HEADS, HEAD_DIM = 12, 128


def _check_geometry(q, k):
    if q.shape != (1, CHUNK_TOKENS, HEADS, HEAD_DIM) or k.shape != (
        1, WINDOW_CHUNKS * CHUNK_TOKENS, HEADS, HEAD_DIM
    ):
        raise ValueError(f"Expected full-window LongLive Q/K in BLHD order, got {q.shape}, {k.shape}")
    if (not q.is_cuda or q.device != k.device or q.dtype != torch.bfloat16
            or k.dtype != q.dtype or q.stride(-1) != 1 or k.stride(-1) != 1):
        raise ValueError("Q and K must be BF16 on the same CUDA device with contiguous head dimension")


@torch.no_grad()
def tile_mass(q, k):
    """Dense probability mass [12, 37, 148] in FP32, averaged over valid query tokens.

    The published collector uses 256-query FP32 matmuls and normalizes each
    individual query token over *all* 18,720 keys before averaging. Padding
    is introduced only for the final sum within each chunk's 37 key tiles.
    """
    _check_geometry(q, k)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type="cuda", enabled=False):
            queries = q[0].permute(1, 0, 2).float().contiguous()
            keys = k[0].permute(1, 2, 0).float().contiguous()
            mass = []
            for start in range(0, CHUNK_TOKENS, 256):
                logits = torch.bmm(queries[:, start:start + 256], keys) * HEAD_DIM ** -0.5
                probabilities = logits.softmax(dim=-1)
                del logits
                full_tiles, tail = divmod(probabilities.shape[1], TILE)
                means = []
                if full_tiles:
                    full = probabilities[:, :full_tiles * TILE]
                    means.append(full.reshape(HEADS, full_tiles, TILE, -1).mean(dim=2))
                    del full
                if tail:
                    means.append(probabilities[:, full_tiles * TILE:].mean(dim=1, keepdim=True))
                by_chunk = torch.cat(means, dim=1).reshape(HEADS, -1, WINDOW_CHUNKS, CHUNK_TOKENS)
                del probabilities
                padded = F.pad(by_chunk, (0, TILES_PER_CHUNK * TILE - CHUNK_TOKENS))
                by_tile = padded.reshape(HEADS, -1, WINDOW_CHUNKS, TILES_PER_CHUNK, TILE)
                mass.append(by_tile.sum(dim=-1).flatten(-2))
            return torch.cat(mass, dim=1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@triton.jit
def _pool_tiles(x, pooled,
                stride_token: tl.constexpr, stride_head: tl.constexpr,
                chunk_tokens: tl.constexpr, tile: tl.constexpr, tiles_per_chunk: tl.constexpr,
                num_tiles: tl.constexpr, dim: tl.constexpr):
    tile_idx = tl.program_id(0)
    head = tl.program_id(1)
    start = (tile_idx % tiles_per_chunk) * tile
    within_chunk = start + tl.arange(0, tile)
    token = (tile_idx // tiles_per_chunk) * chunk_tokens + within_chunk
    channels = tl.arange(0, dim)
    values = tl.load(x + token[:, None] * stride_token + head * stride_head + channels[None, :],
                     mask=within_chunk[:, None] < chunk_tokens, other=0.0)
    count = tl.minimum(tile, chunk_tokens - start)
    mean = tl.sum(values.to(tl.float32), axis=0) / count
    tl.store(pooled + (head * num_tiles + tile_idx) * dim + channels, mean)


@triton.jit
def _center_keys(pooled, centered,
                 chunk_tokens: tl.constexpr, tile: tl.constexpr, tiles_per_chunk: tl.constexpr,
                 num_tiles: tl.constexpr, dim: tl.constexpr, rows: tl.constexpr):
    head = tl.program_id(0)
    indices = tl.arange(0, rows)
    offset = (head * num_tiles + indices[:, None]) * dim + tl.arange(0, dim)[None, :]
    mean = tl.load(pooled + offset, mask=indices[:, None] < num_tiles, other=0.0)
    counts = tl.minimum(tile, chunk_tokens - (indices % tiles_per_chunk) * tile)
    weighted = tl.where(indices[:, None] < num_tiles, mean * counts[:, None], 0.0)
    global_mean = tl.sum(weighted, axis=0) / ((num_tiles // tiles_per_chunk) * chunk_tokens)
    # Historical selector rounds the global valid-token mean to BF16 before subtraction.
    global_mean = global_mean.to(tl.bfloat16).to(tl.float32)
    tl.store(centered + offset, mean - global_mean[None, :], mask=indices[:, None] < num_tiles)


@triton.jit
def _rank_tiles(scores, ranking, num_queries: tl.constexpr, num_keys: tl.constexpr, rows: tl.constexpr):
    query = tl.program_id(0)
    head = tl.program_id(1)
    index = tl.arange(0, rows)
    row = (head * num_queries + query) * num_keys
    score = tl.load(scores + row + index, mask=index < num_keys, other=0.0)
    bits = score.to(tl.uint16, bitcast=True).to(tl.uint32)
    bits = tl.where(score == 0, 0, bits)  # Positive and negative zero are tied.
    ordered = tl.where((bits & 32768) != 0, (~bits) & 65535, bits ^ 32768)
    # Descending BF16 score first, then ascending original K tile ID.
    key = tl.where(index < num_keys, (ordered << 8) + (255 - index), 0).to(tl.uint32)
    sorted_keys = tl.sort(key, descending=True)
    tl.store(ranking + row + index, 255 - (sorted_keys & 255), mask=index < num_keys)


@torch.no_grad()
def selector_rank(q, k):
    """Return uint8 [12, 37, 148] K tile IDs in the online selector's exact order."""
    _check_geometry(q, k)
    qp = q.new_empty((HEADS, TILES_PER_CHUNK, HEAD_DIM))
    kp = k.new_empty((HEADS, KEY_TILES, HEAD_DIM), dtype=torch.float32)
    kc = k.new_empty((HEADS, KEY_TILES, HEAD_DIM))
    for x, out, tiles in ((q, qp, TILES_PER_CHUNK), (k, kp, KEY_TILES)):
        _pool_tiles[(tiles, HEADS)](x, out, x.stride(1), x.stride(2), CHUNK_TOKENS, TILE,
                                    TILES_PER_CHUNK, tiles, HEAD_DIM, num_warps=4)
    rows = triton.next_power_of_2(KEY_TILES)
    _center_keys[(HEADS,)](kp, kc, CHUNK_TOKENS, TILE, TILES_PER_CHUNK, KEY_TILES,
                           HEAD_DIM, rows, num_warps=8)
    with torch.autocast(device_type="cuda", enabled=False):
        scores = torch.bmm(qp, kc.transpose(1, 2))
    rank = torch.empty_like(scores, dtype=torch.uint8)
    _rank_tiles[(TILES_PER_CHUNK, HEADS)](scores, rank, TILES_PER_CHUNK, KEY_TILES,
                                         rows, num_warps=4)
    return rank
