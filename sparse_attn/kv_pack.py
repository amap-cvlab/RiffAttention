"""CPU-only validation and one-launch dispatch for native KVContext views."""
from dataclasses import dataclass


UNIT = 4680
PADDED_UNIT = 4736
UNITS = 4
HEADS = 12
DIM = 128
MAX_SEGMENTS = 6  # two native windows, at most three views in each window
BLOCK = 4096


@dataclass(frozen=True)
class SegmentLayout:
    segments: tuple
    starts: tuple
    lengths: tuple
    k_token_strides: tuple
    k_head_strides: tuple
    v_token_strides: tuple
    v_head_strides: tuple


def describe_segments(context, *, device, dtype):
    """Describe ordered views without reading tensor values or allocating CUDA data.

    The source views already encode the native roll/current/sink semantics. This
    adapter only concatenates their logical token order and inserts unit padding.
    """
    raw = getattr(context, "segments", None)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("Expected a nonempty KVContext.segments sequence")
    segments, starts, lengths = [], [], []
    position = 0
    for pair in raw:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Each KV segment must contain a K/V tensor pair")
        k, v = pair
        if tuple(k.shape) != tuple(v.shape):
            raise ValueError("K/V segment shapes differ")
        for value in pair:
            if (len(value.shape) != 4 or value.shape[0] != 1 or
                    tuple(value.shape[2:]) != (HEADS, DIM) or
                    value.device != device or value.dtype != dtype or
                    value.stride(-1) != 1):
                raise ValueError("KV segments must share CUDA BF16[1,L,12,128] geometry and last stride 1")
        length = int(k.shape[1])
        if length:
            starts.append(position)
            lengths.append(length)
            segments.append((k, v))
            position += length
    if position != UNITS * UNIT:
        raise ValueError(f"Sparse KV context must contain {UNITS * UNIT} native tokens; found {position}")
    if len(segments) > MAX_SEGMENTS:
        raise ValueError(f"Native KV context exceeds {MAX_SEGMENTS} nonempty segments")
    return SegmentLayout(tuple(segments), tuple(starts), tuple(lengths),
        tuple(k.stride(1) for k, _ in segments), tuple(k.stride(2) for k, _ in segments),
        tuple(v.stride(1) for _, v in segments), tuple(v.stride(2) for _, v in segments))


def gather_context(context, output_k, output_v):
    """Copy all source K/V views directly to padded storage in one CUDA kernel."""
    if (tuple(output_k.shape) != (1, UNITS * PADDED_UNIT, HEADS, DIM) or
            tuple(output_v.shape) != tuple(output_k.shape) or
            output_v.device != output_k.device or output_v.dtype != output_k.dtype or
            not output_k.is_contiguous() or not output_v.is_contiguous()):
        raise ValueError("Expected contiguous paired padded K/V output buffers")
    layout = describe_segments(context, device=output_k.device, dtype=output_k.dtype)
    from ._kv_kernels import gather_padded
    # Fixed pointer arity, dynamic source pointers, and host-only shape/stride
    # constants avoid per-call descriptor tensors or host-to-device transfers.
    missing = MAX_SEGMENTS - len(layout.segments)
    pointers = tuple(value for pair in layout.segments for value in pair)
    pointers += layout.segments[0] * missing
    zeros = (0,) * missing
    elements = UNITS * PADDED_UNIT * HEADS * DIM
    # Scalar constexpr arguments avoid tuple indexing in Triton 3.2. Keep this
    # direct launch free of metadata dictionaries, wrappers and pointer caches.
    # The six segment blocks are compiled into one GPU kernel invocation.
    gather_padded[((elements + BLOCK - 1) // BLOCK,)](
        *pointers, output_k, output_v,
        *(layout.starts + zeros), *(layout.lengths + zeros),
        *(layout.k_token_strides + zeros), *(layout.k_head_strides + zeros),
        *(layout.v_token_strides + zeros), *(layout.v_head_strides + zeros),
        UNIT=UNIT, PADDED_UNIT=PADDED_UNIT, ELEMENTS=elements, BLOCK=BLOCK,
        num_warps=4)
    return layout
