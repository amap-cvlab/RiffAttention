"""Native BLHD get_block_map selector, only for listed unstable heads.

SLA semantics: valid-token tile means; Q stored in input dtype; K pooled in
FP32 then subtract global valid-token mean rounded to input dtype; residual
stored in input dtype; pooled matmul in input dtype. Explicit deterministic
BF16 score ties: smaller K tile wins. K pooling reads aligned storage and excludes each unit's padding.
The reduction tree is specified here and shared by calibration and inference.
"""
import torch
import triton
import triton.language as tl

from ._kv_kernels import pool_padded


@triton.jit
def _pool(X, HEADS, P, L:tl.constexpr, H:tl.constexpr, D:tl.constexpr,
          SL:tl.constexpr, SH:tl.constexpr, UNIT:tl.constexpr, NT:tl.constexpr,
          NK:tl.constexpr, TILE:tl.constexpr):
    tile=tl.program_id(0); u=tl.program_id(1)
    head=tl.load(HEADS+u)
    r=tl.arange(0,TILE); d=tl.arange(0,D)
    within=(tile%NT)*TILE+r; token=(tile//NT)*UNIT+within
    x=tl.load(X+token[:,None]*SL+head*SH+d[None,:],
              (within[:,None]<UNIT)&(token[:,None]<L),other=0)
    count=tl.minimum(TILE,UNIT-(tile%NT)*TILE)
    mean=tl.sum(x.to(tl.float32),axis=0)/count
    tl.store(P+(u*NK+tile)*D+d,mean)

@triton.jit
def _center(P, C, D:tl.constexpr, NK:tl.constexpr, UNIT:tl.constexpr,
            NT:tl.constexpr, TILE:tl.constexpr, R:tl.constexpr):
    u=tl.program_id(0); d=tl.arange(0,D); t=tl.arange(0,R)
    mean=tl.load(P+(u*NK+t[:,None])*D+d[None,:],t[:,None]<NK,other=0)
    counts=tl.minimum(TILE,UNIT-(t%NT)*TILE)
    weighted=tl.where(t[:,None]<NK,mean*counts[:,None],0.)
    km=tl.sum(weighted,axis=0)/(NK//NT*UNIT)
    # Upstream real_token_mean returns the input dtype before km.float().
    km=km.to(C.dtype.element_ty).to(tl.float32)
    residual=mean-km[None,:]
    tl.store(C+(u*NK+t[:,None])*D+d[None,:],residual,t[:,None]<NK)

@triton.jit
def _rank(S, RANK, NQ:tl.constexpr, NK:tl.constexpr, R:tl.constexpr):
    row=tl.program_id(0); u=tl.program_id(1); j=tl.arange(0,R)
    s=tl.load(S+(u*NQ+row)*NK+j,j<NK,other=0)
    bits=s.to(tl.uint16,bitcast=True).to(tl.uint32)
    bits=tl.where(s==0,0,bits)
    ordered=tl.where((bits&32768)!=0,(~bits)&65535,bits^32768)
    # BF16 score order + ascending ID for exact score ties, no perturbation.
    key=tl.where(j<NK,(ordered<<8)+(255-j),0).to(tl.uint32)
    keys=tl.sort(key,descending=True)
    ids=255-(keys&255)
    tl.store(RANK+(u*NQ+row)*NK+j,ids,j<NK)

class Selector:
    """Persistent BF16 rank buffers for dynamic heads in a phase/layer plan."""

    def __init__(self, heads, device):
        self.head_list = list(heads)
        self.u = len(heads)
        self.heads = torch.tensor(heads, device=device, dtype=torch.int32)
        self.qp = torch.empty(self.u, 37, 128, device=device, dtype=torch.bfloat16)
        self.kp = torch.empty(self.u, 148, 128, device=device, dtype=torch.float32)
        self.kc = torch.empty(self.u, 148, 128, device=device, dtype=torch.bfloat16)
        self.scores = torch.empty(self.u, 37, 148, device=device, dtype=torch.bfloat16)
        self.rank = torch.empty(self.u, 37, 148, device=device, dtype=torch.int32)

    def pool(self, q, padded_k):
        _pool[(37, self.u)](
            q, self.heads, self.qp, q.shape[1], 12, 128,
            q.stride(1), q.stride(2), 4680, 37, 37, 128, num_warps=4,
        )
        pool_padded[(148, self.u)](
            padded_k, self.heads, self.kp, padded_k.shape[1], 12, 128,
            padded_k.stride(1), padded_k.stride(2), 4680, 37, 148, 128, num_warps=4,
        )
        _center[(self.u,)](self.kp, self.kc, 128, 148, 4680, 37, 128, 256, num_warps=8)

    def compute_scores(self):
        torch.bmm(self.qp, self.kc.transpose(1, 2), out=self.scores)

    def rank_tiles(self):
        _rank[(37, self.u)](self.scores, self.rank, 37, 148, 256, num_warps=4)

    def select(self, q, padded_k):
        if self.u:
            self.pool(q, padded_k)
            self.compute_scores()
            self.rank_tiles()
        return self.rank
