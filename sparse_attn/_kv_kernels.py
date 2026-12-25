"""CUDA kernels imported only by explicit inference or numerical validation."""
import triton
import triton.language as tl


@triton.jit
def gather_padded(K0, V0, K1, V1, K2, V2, K3, V3, K4, V4, K5, V5, OUT_K, OUT_V,
                        STARTS_0: tl.constexpr, STARTS_1: tl.constexpr,
                        STARTS_2: tl.constexpr, STARTS_3: tl.constexpr,
                        STARTS_4: tl.constexpr, STARTS_5: tl.constexpr,
                        LENGTHS_0: tl.constexpr, LENGTHS_1: tl.constexpr,
                        LENGTHS_2: tl.constexpr, LENGTHS_3: tl.constexpr,
                        LENGTHS_4: tl.constexpr, LENGTHS_5: tl.constexpr,
                        KSL_0: tl.constexpr, KSL_1: tl.constexpr,
                        KSL_2: tl.constexpr, KSL_3: tl.constexpr,
                        KSL_4: tl.constexpr, KSL_5: tl.constexpr,
                        KSH_0: tl.constexpr, KSH_1: tl.constexpr,
                        KSH_2: tl.constexpr, KSH_3: tl.constexpr,
                        KSH_4: tl.constexpr, KSH_5: tl.constexpr,
                        VSL_0: tl.constexpr, VSL_1: tl.constexpr,
                        VSL_2: tl.constexpr, VSL_3: tl.constexpr,
                        VSL_4: tl.constexpr, VSL_5: tl.constexpr,
                        VSH_0: tl.constexpr, VSH_1: tl.constexpr,
                        VSH_2: tl.constexpr, VSH_3: tl.constexpr,
                        VSH_4: tl.constexpr, VSH_5: tl.constexpr,
                        UNIT: tl.constexpr, PADDED_UNIT: tl.constexpr,
                        ELEMENTS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    padded_token = offset // (12 * 128)
    head = (offset // 128) % 12
    channel = offset % 128
    within = padded_token % PADDED_UNIT
    native_token = (padded_token // PADDED_UNIT) * UNIT + within
    valid = (offset < ELEMENTS) & (within < UNIT)
    kval = tl.full((BLOCK,), 0, tl.bfloat16)
    vval = tl.full((BLOCK,), 0, tl.bfloat16)
    if LENGTHS_0 > 0:
        local = native_token - STARTS_0
        selected = valid & (local >= 0) & (local < LENGTHS_0)
        k = tl.load(K0 + local * KSL_0 + head * KSH_0 + channel, selected, other=0)
        v = tl.load(V0 + local * VSL_0 + head * VSH_0 + channel, selected, other=0)
        kval = tl.where(selected, k, kval)
        vval = tl.where(selected, v, vval)
    if LENGTHS_1 > 0:
        local = native_token - STARTS_1
        selected = valid & (local >= 0) & (local < LENGTHS_1)
        k = tl.load(K1 + local * KSL_1 + head * KSH_1 + channel, selected, other=0)
        v = tl.load(V1 + local * VSL_1 + head * VSH_1 + channel, selected, other=0)
        kval = tl.where(selected, k, kval)
        vval = tl.where(selected, v, vval)
    if LENGTHS_2 > 0:
        local = native_token - STARTS_2
        selected = valid & (local >= 0) & (local < LENGTHS_2)
        k = tl.load(K2 + local * KSL_2 + head * KSH_2 + channel, selected, other=0)
        v = tl.load(V2 + local * VSL_2 + head * VSH_2 + channel, selected, other=0)
        kval = tl.where(selected, k, kval)
        vval = tl.where(selected, v, vval)
    if LENGTHS_3 > 0:
        local = native_token - STARTS_3
        selected = valid & (local >= 0) & (local < LENGTHS_3)
        k = tl.load(K3 + local * KSL_3 + head * KSH_3 + channel, selected, other=0)
        v = tl.load(V3 + local * VSL_3 + head * VSH_3 + channel, selected, other=0)
        kval = tl.where(selected, k, kval)
        vval = tl.where(selected, v, vval)
    if LENGTHS_4 > 0:
        local = native_token - STARTS_4
        selected = valid & (local >= 0) & (local < LENGTHS_4)
        k = tl.load(K4 + local * KSL_4 + head * KSH_4 + channel, selected, other=0)
        v = tl.load(V4 + local * VSL_4 + head * VSH_4 + channel, selected, other=0)
        kval = tl.where(selected, k, kval)
        vval = tl.where(selected, v, vval)
    if LENGTHS_5 > 0:
        local = native_token - STARTS_5
        selected = valid & (local >= 0) & (local < LENGTHS_5)
        k = tl.load(K5 + local * KSL_5 + head * KSH_5 + channel, selected, other=0)
        v = tl.load(V5 + local * VSL_5 + head * VSH_5 + channel, selected, other=0)
        kval = tl.where(selected, k, kval)
        vval = tl.where(selected, v, vval)
    tl.store(OUT_K + offset, kval, offset < ELEMENTS)
    tl.store(OUT_V + offset, vval, offset < ELEMENTS)

@triton.jit
def pool_padded(X, HEADS, P, L:tl.constexpr, H:tl.constexpr, D:tl.constexpr,
                SL:tl.constexpr, SH:tl.constexpr, UNIT:tl.constexpr, NT:tl.constexpr,
                NK:tl.constexpr, TILE:tl.constexpr):
    tile=tl.program_id(0); u=tl.program_id(1)
    head=tl.load(HEADS+u)
    r=tl.arange(0,TILE); d=tl.arange(0,D)
    within=(tile%NT)*TILE+r; token=tile*TILE+r
    x=tl.load(X+token[:,None]*SL+head*SH+d[None,:],
              (within[:,None]<UNIT)&(token[:,None]<L),other=0)
    count=tl.minimum(TILE,UNIT-(tile%NT)*TILE)
    mean=tl.sum(x.to(tl.float32),axis=0)/count
    tl.store(P+(u*NK+tile)*D+d,mean)
