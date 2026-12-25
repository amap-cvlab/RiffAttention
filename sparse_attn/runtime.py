"""Tile-aligned sparse self-attention for the 30-layer LongLive generator."""
from types import SimpleNamespace

import numpy as np

from .kv_pack import DIM, HEADS, PADDED_UNIT, UNIT, UNITS, gather_context


PHASES = 5  # Four denoising forwards followed by one cache update.
LAYERS = 30
DENSE_BLOCKS = 3
Q_SHAPE = (1, UNIT, HEADS, DIM)


class Workspace:
    """Padded GPU buffers shared by sequential layer/phase plans on one stream."""

    def __init__(self, device):
        import torch

        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Sparse attention requires an available CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
        self.stream = torch.cuda.current_stream(self.device).cuda_stream
        shape = (1, UNITS * PADDED_UNIT, HEADS, DIM)
        self.k = torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        self.v = torch.empty_like(self.k)

    def gather(self, context):
        import torch

        if torch.cuda.current_stream(self.device).cuda_stream != self.stream:
            raise RuntimeError("Use the workspace on its creating CUDA stream")
        gather_context(context, self.k, self.v)


class Plan:
    """One phase/layer's fixed tile lists, dynamic budgets and online selector."""

    def __init__(self, assets, phase, layer, device="cuda", *, workspace=None):
        import torch
        from .selector import Selector

        if not 0 <= phase < PHASES or not 0 <= layer < LAYERS:
            raise ValueError("Expected a phase in 0..4 and a layer in 0..29")
        self.workspace = Workspace(device) if workspace is None else workspace
        device = self.workspace.device
        fixed = assets.eligible[phase, layer]
        lut = assets.lut[phase, layer]
        counts = assets.counts[phase, layer]
        budgets = assets.budgets[phase, layer]
        if (fixed.shape != (HEADS,) or fixed.dtype != np.bool_ or
                lut.shape != (HEADS, 37, 148) or counts.shape != (HEADS, 37) or
                budgets.shape != (HEADS, 37) or
                any(a.dtype.kind not in "iu" for a in (lut, counts, budgets))):
            raise ValueError("Incompatible LongLive LUT, head mask or per-query budgets")
        active = np.arange(148) < counts[..., None]
        if (np.any((counts < 1) | (counts > 148)) or
                np.any(active & ((lut < 0) | (lut >= 148))) or
                np.any(budgets[fixed] != 0) or np.any((budgets[~fixed] < 1) | (budgets[~fixed] > 148))):
            raise ValueError("Invalid key tile ID, row count or dynamic budget")
        self.heads = np.flatnonzero(~fixed).tolist()
        self.selector = Selector(self.heads, device)
        self.table = {
            "lut": torch.tensor(lut, dtype=torch.int32, device=device).contiguous(),
            "counts": torch.tensor(counts, dtype=torch.int32, device=device).contiguous(),
            "width": torch.tensor([lut.shape[-1]], dtype=torch.int32, device=device),
        }
        slots = np.full(HEADS, -1, dtype=np.int32)
        slots[self.heads] = np.arange(len(self.heads))
        self.slot = torch.tensor(slots, device=device)
        self.budget = torch.tensor(budgets, dtype=torch.int32, device=device).contiguous()
        self.attention_calls = 0

    def attend(self, q):
        import torch
        from .attention import attention

        return attention(q, self.workspace.k, self.workspace.v, self.table,
                         self.selector, self.budget, self.slot, torch.empty_like(q))

    def run_context(self, q, context):
        """Gather cache/current segments, rank dynamic heads, then attend."""
        import torch

        if (tuple(q.shape) != Q_SHAPE or q.dtype != torch.bfloat16 or
                q.device != self.workspace.device or q.stride(-1) != 1):
            raise ValueError("Expected CUDA BF16[1,4680,12,128] Q with last stride 1")
        self.workspace.gather(context)
        self.selector.select(q, self.workspace.k)
        out = self.attend(q)
        self.attention_calls += 1
        return out

    def __call__(self, q, k, v):
        """Use a single native K/V segment, including for standalone inference."""
        return self.run_context(q, SimpleNamespace(segments=[(k, v)]))


class Controller:
    """Choose the self-attention plan for each temporal block, phase and layer."""

    def __init__(self, pipeline, assets, device="cuda", blocks=40):
        if not 1 <= blocks <= 40:
            raise ValueError("Expected 1..40 temporal blocks")
        self.blocks = blocks
        self.model = pipeline.generator.model
        if self.model.attention_controller is not None:
            raise ValueError("The generator already has an attention controller")
        if len(self.model.blocks) != LAYERS:
            raise ValueError("Expected 30 LongLive transformer layers")
        workspace = Workspace(device)
        self.plans = {
            (phase, layer): Plan(assets, phase, layer, device, workspace=workspace)
            for phase in range(PHASES) for layer in range(LAYERS)
        }
        self.model.attention_controller = self
        self.begin()

    def begin(self):
        if self.model.attention_controller is not self:
            raise RuntimeError("Controller is closed")
        self._forwards = 0
        self._layers_seen = set()
        self.context = None
        for block in self.model.blocks:
            block.self_attn.fa2.calls = 0
            block.cross_attn.fa2.calls = 0
        for plan in self.plans.values():
            plan.attention_calls = 0

    def start_forward(self, current_start):
        block, phase = divmod(self._forwards, PHASES)
        if block >= self.blocks or current_start != block * UNIT:
            raise RuntimeError("Generator forward disagrees with the expected block/phase order")
        if self._forwards and len(self._layers_seen) != LAYERS:
            raise RuntimeError("Previous generator forward skipped self-attention layers")
        self.context = (block, phase)
        self._layers_seen.clear()
        self._forwards += 1

    def plan_for_layer(self, layer):
        """Use dense FA2 for the first three blocks, then this phase/layer's tile plan."""
        if self.context is None or layer in self._layers_seen:
            raise RuntimeError("Unexpected self-attention call")
        self._layers_seen.add(layer)
        block, phase = self.context
        if block < DENSE_BLOCKS:
            return None
        return self.plans[phase, layer]

    def validate(self):
        if self._forwards != self.blocks * PHASES or len(self._layers_seen) != LAYERS:
            raise RuntimeError("Incomplete LongLive forward routing")

        dense_blocks = min(self.blocks, DENSE_BLOCKS)
        sparse_blocks = self.blocks - dense_blocks
        dense = [block.self_attn.fa2.calls for block in self.model.blocks]
        cross = [block.cross_attn.fa2.calls for block in self.model.blocks]
        for kind, observed, expected in (("dense_self", dense, dense_blocks * PHASES),
                                         ("cross", cross, self.blocks * PHASES)):
            if observed != [expected] * LAYERS:
                raise RuntimeError(f"FA2 {kind} expected {expected} calls per layer, observed {observed}")
        for (phase, layer), plan in self.plans.items():
            if plan.attention_calls != sparse_blocks:
                raise RuntimeError(f"Sparse attention phase {phase}, layer {layer} expected "
                                   f"{sparse_blocks} calls, observed {plan.attention_calls}")
        return dict(
            status="PASS",
            generation_blocks=self.blocks,
            attention_calls=self.blocks * PHASES * LAYERS,
            dense_attention_calls=sum(dense),
            sparse_attention_calls=sparse_blocks * PHASES * LAYERS,
            sparse_cache_attention_calls=sparse_blocks * LAYERS,
            cross_attention_calls=sum(cross),
            fa2_calls_by_layer={"dense_self": dense, "cross": cross},
        )

    def close(self):
        if self.model.attention_controller is self:
            self.model.attention_controller = None
