# Upstream SLA kernel: Copyright (c) 2025 by SLA team. Licensed under Apache-2.0.
# Its online softmax was adapted for per-query tile selection and padded KV blocks.
"""Tile-aligned per-query attention over four padded 4680-token KV units."""
import torch
import triton
import triton.language as tl

from ._stages import _resolve_num_stages, estimate_num_stages


_PLAIN_STAGES = {}


@triton.jit
def _forward_plain_padded(Q,K,V,O,LUT,COUNTS,SLOT,DYNAMIC,BUDGET,WIDTH,
             LQ:tl.constexpr,LK:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
             QB:tl.constexpr,QL:tl.constexpr,QH:tl.constexpr,
             KB:tl.constexpr,KL:tl.constexpr,KH:tl.constexpr,
             VB:tl.constexpr,VL:tl.constexpr,VH:tl.constexpr,
             OB:tl.constexpr,OL:tl.constexpr,OH:tl.constexpr,
             UNIT:tl.constexpr,TILES:tl.constexpr,M:tl.constexpr,N:tl.constexpr,
             BUDGET_HEAD_STRIDE:tl.constexpr,BUDGET_QUERY_STRIDE:tl.constexpr):
    row=tl.program_id(0)
    bh=tl.program_id(1)
    batch=bh//H
    head=bh%H
    qm=row*M+tl.arange(0,M)
    rn=tl.arange(0,N)
    rd=tl.arange(0,D)
    q=tl.load(Q+batch*QB+qm[:,None]*QL+head*QH+rd[None,:],qm[:,None]<LQ,other=0)
    width=tl.load(WIDTH)
    slot=tl.load(SLOT+head)
    if slot>=0:
        count=tl.load(BUDGET+head*BUDGET_HEAD_STRIDE+row*BUDGET_QUERY_STRIDE)
        ptr=DYNAMIC+(slot*tl.cdiv(LQ,M)+row)*(LK//UNIT*TILES)
    else:
        count=tl.load(COUNTS+bh*tl.cdiv(LQ,M)+row)
        ptr=LUT+(bh*tl.cdiv(LQ,M)+row)*width
    maximum=tl.full((M,),-float('inf'),tl.float32)
    denom=tl.zeros((M,),tl.float32)
    acc=tl.zeros((M,D),tl.float32)
    for j in range(count):
        tile=tl.load(ptr+j)
        unit=tile//TILES
        within=(tile%TILES)*N+rn
        token=unit*UNIT+within
        storage_token=tile*N+rn
        valid=(within<UNIT)&(token<LK)
        k=tl.load(K+batch*KB+head*KH+storage_token[None,:]*KL+rd[:,None],valid[None,:],other=0)
        v=tl.load(V+batch*VB+head*VH+storage_token[:,None]*VL+rd[None,:],valid[:,None],other=0)
        scores=tl.dot(q,k)*(D**-0.5*1.4426950408889634)
        scores=tl.where(valid[None,:],scores,-float('inf'))
        next_max=tl.maximum(maximum,tl.max(scores,1))
        weights=tl.exp2(scores-next_max[:,None])
        correction=tl.exp2(maximum-next_max)
        acc=acc*correction[:,None]+tl.dot(weights.to(v.dtype),v)
        denom=denom*correction+tl.sum(weights,1)
        maximum=next_max
    result=acc/denom[:,None]
    tl.store(O+batch*OB+head*OH+qm[:,None]*OL+rd[None,:],result.to(O.dtype.element_ty),qm[:,None]<LQ)


def attention(q, k, v, table, selector, budget, slot, out):
    """Use offline tile IDs for fixed heads and this query's ranked IDs for dynamic heads."""
    unit = 4680
    budget_head_stride, budget_query_stride = budget.stride()

    def launch(stages):
        return _forward_plain_padded[(triton.cdiv(unit, 128), 12)](
            q, k, v, out, table["lut"], table["counts"], slot, selector.rank,
            budget, table["width"], unit, 4 * unit, 12, 128,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
            unit, triton.cdiv(unit, 128), 128, 128, budget_head_stride,
            budget_query_stride, num_warps=8, num_stages=stages,
        )

    key = (q.device.index, unit, budget_head_stride, budget_query_stride)
    if key not in _PLAIN_STAGES:
        estimate = estimate_num_stages(128, 128, 128, q.element_size(), q.device)
        _PLAIN_STAGES[key] = _resolve_num_stages(launch, estimate, q.device)[0]
    launch(_PLAIN_STAGES[key])
    return out
