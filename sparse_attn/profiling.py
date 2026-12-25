"""Instance-local CUDA event profiling for a single LongLive inference."""
from contextlib import ExitStack, contextmanager
from functools import wraps

from .runtime import DENSE_BLOCKS, LAYERS, PHASES, UNIT


_MISSING = object()


class _Span:
    __slots__ = ("label", "block", "phase", "layer", "parent", "start", "end", "child_ms")

    def __init__(self, label, block, phase, layer, parent, start, end):
        self.label = label
        self.block, self.phase, self.layer = block, phase, layer
        self.parent = parent
        self.start, self.end = start, end
        self.child_ms = 0.0


def _add_time(table, label, duration, exclusive):
    if label not in table:
        table[label] = dict(calls=0, total_ms=0.0, exclusive_ms=0.0)
    row = table[label]
    row["calls"] += 1
    row["total_ms"] += duration
    row["exclusive_ms"] += exclusive
    row["mean_ms"] = row["total_ms"] / row["calls"]


def _summarize(records):
    """Consume completed events in child-first order and retain only the printed totals."""
    order = dict.fromkeys(span.label for span in records)
    components, blocks, phases, layers = {}, {}, {}, {}
    while records:
        span = records.pop()
        duration = span.start.elapsed_time(span.end)
        if span.parent is not None:
            span.parent.child_ms += duration
        exclusive = max(0.0, duration - span.child_ms)
        _add_time(components, span.label, duration, exclusive)
        if span.label == "temporal_block":
            _add_time(blocks.setdefault(str(span.block), {}), span.label, duration, exclusive)
        elif span.label == "generator":
            _add_time(phases.setdefault(str(span.phase), {}), span.label, duration, exclusive)
        elif span.label == "transformer_layer":
            _add_time(layers.setdefault(str(span.layer), {}), span.label, duration, exclusive)
    return dict(components={label: components[label] for label in order},
                blocks=blocks, phases=phases, layers=layers)


class DetailedProfiler:
    """Install event recording for one inference and restore all instance bindings on exit."""

    def __init__(self, pipeline, controller, blocks):
        if controller.blocks != blocks:
            raise ValueError("Profiler and sparse controller must use the same number of blocks")
        self.pipeline = pipeline
        self.controller = controller
        self.blocks = blocks
        self._records = []
        self._stack = []
        self._cleanup = ExitStack()
        self._forwards = 0
        self._state = "new"
        self._result = None

    @contextmanager
    def span(self, label, *, layer=None, block=None, phase=None):
        parent = self._stack[-1] if self._stack else None
        if parent is not None:
            block = parent.block if block is None else block
            phase = parent.phase if phase is None else phase
            layer = parent.layer if layer is None else layer
        start = self._cuda.Event(enable_timing=True)
        end = self._cuda.Event(enable_timing=True)
        span = _Span(label, block, phase, layer, parent, start, end)
        self._records.append(span)
        self._stack.append(span)
        start.record()
        try:
            yield
        finally:
            end.record()
            if self._stack.pop() is not span:
                raise RuntimeError("CUDA event spans exited out of order")

    def _replace(self, obj, name, value):
        old = vars(obj).get(name, _MISSING)
        setattr(obj, name, value)
        if old is _MISSING:
            self._cleanup.callback(delattr, obj, name)
        else:
            self._cleanup.callback(setattr, obj, name, old)

    def _wrap(self, obj, name, label, **location):
        original = getattr(obj, name)

        @wraps(original)
        def timed(*args, **kwargs):
            with self.span(label, **location):
                return original(*args, **kwargs)

        self._replace(obj, name, timed)

    def _module(self, module, label, **location):
        # Hooks record the same layer calls that ordinary inference executes.
        active = []

        def before(_module, _inputs):
            scope = self.span(label, **location)
            scope.__enter__()
            active.append(scope)

        def after(_module, _inputs, _output):
            if active:
                active.pop().__exit__(None, None, None)

        self._cleanup.callback(module.register_forward_pre_hook(before).remove)
        self._cleanup.callback(module.register_forward_hook(after, always_call=True).remove)

    def _install(self):
        pipe = self.pipeline
        if getattr(pipe, "_detailed_profiler", None) is not None:
            raise RuntimeError("A detailed profiler is already installed")
        self._replace(pipe, "_detailed_profiler", self)
        self._wrap(pipe, "inference", "inference")
        self._module(pipe.text_encoder, "text_encoder")
        self._wrap(pipe, "_initialize_kv_cache", "initialize_kv_cache")
        self._wrap(pipe, "_initialize_crossattn_cache", "initialize_cross_cache")
        self._wrap(pipe.vae, "decode_to_pixel", "vae_decode")

        generator = pipe.generator
        original_forward = generator.forward

        @wraps(original_forward)
        def generator_forward(*args, **kwargs):
            block, phase = divmod(self._forwards, PHASES)
            if kwargs["current_start"] != block * UNIT:
                raise RuntimeError("Unexpected temporal block in detailed inference")
            self._forwards += 1
            with self.span("generator", block=block, phase=phase):
                return original_forward(*args, **kwargs)

        self._replace(generator, "forward", generator_forward)
        add_noise = pipe.scheduler.add_noise

        @wraps(add_noise)
        def scheduler_noise(*args, **kwargs):
            block, phase = divmod(self._forwards - 1, PHASES)
            with self.span("scheduler_noise", block=block, phase=phase):
                return add_noise(*args, **kwargs)

        self._replace(pipe.scheduler, "add_noise", scheduler_noise)
        model = generator.model
        self._wrap(model, "_embed", "embed")
        self._wrap(model, "_apply_cache_updates", "kv_update")
        self._module(model.head, "head")
        self._wrap(model, "unpatchify", "unpatchify")
        for layer, module in enumerate(model.blocks):
            self._module(module, "transformer_layer", layer=layer)
            self._module(module.self_attn, "self_attn")
            self._module(module.cross_attn, "cross_attn")
            self._module(module.self_attn.fa2, "fa2_dense_self_attention")
            self._module(module.cross_attn.fa2, "fa2_cross_attention")
            self._module(module.ffn, "ffn")
            self._module(module.self_attn.o, "o_proj")
            for name, label in (
                    ("_project_qkv", "qkv_proj"), ("_apply_rope", "rope"),
                    ("_prepare_kv", "kv_build"), ("_build_kv_context", "kv_context"),
                    ("_materialize_dense_kv", "kv_materialize"), ("_attend_context", "attn_core")):
                self._wrap(module.self_attn, name, label)

        # The workspace belongs to this controller and is shared by all 150 plans.
        self._wrap(self.controller.plans[0, 0].workspace, "gather", "kv_gather")
        for plan in self.controller.plans.values():
            self._wrap(plan, "run_context", "tile_aligned_attention")
            self._wrap(plan, "attend", "triton_sparse_attention")
            if plan.selector.u:
                self._wrap(plan.selector, "select", "dynamic_selector")
                self._wrap(plan.selector, "pool", "dynamic_pool")
                self._wrap(plan.selector, "compute_scores", "dynamic_scores")
                self._wrap(plan.selector, "rank_tiles", "dynamic_topk")

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError("Use one DetailedProfiler per inference")
        import torch

        self._cuda = torch.cuda
        self._device = self.controller.plans[0, 0].workspace.device
        try:
            self._install()
        except BaseException:
            self._cleanup.close()
            self._state = "failed"
            raise
        self._state = "running"
        return self

    def __exit__(self, exc_type, error, traceback):
        self._cleanup.close()
        self._state = "complete" if exc_type is None else "failed"

    def _check_counts(self, components):
        blocks = self.blocks
        sparse_blocks = max(0, blocks - DENSE_BLOCKS)
        layers = blocks * PHASES * LAYERS
        sparse = sparse_blocks * PHASES * LAYERS
        selectors = sparse_blocks * sum(plan.selector.u > 0 for plan in self.controller.plans.values())
        expected = {name: 1 for name in (
            "inference", "text_encoder", "initialize_kv_cache", "initialize_cross_cache",
            "temporal_loop", "vae_decode", "vae_normalization")}
        expected.update(temporal_block=blocks, generator=blocks * PHASES, scheduler_noise=blocks * 3,
                        fa2_dense_self_attention=layers - sparse, kv_materialize=layers - sparse)
        for name in ("transformer_layer", "self_attn", "qkv_proj", "rope", "kv_build", "kv_context",
                     "attn_core", "o_proj", "cross_attn", "fa2_cross_attention", "ffn"):
            expected[name] = layers
        for name in ("tile_aligned_attention", "kv_gather", "triton_sparse_attention"):
            expected[name] = sparse
        for name in ("dynamic_selector", "dynamic_pool", "dynamic_scores", "dynamic_topk"):
            expected[name] = selectors
        for name, count in expected.items():
            actual = components.get(name, {}).get("calls", 0)
            if actual != count:
                raise RuntimeError(f"Detailed profile expected {count} calls to {name}, observed {actual}")

    def report(self):
        """Resolve all event durations after inference using one device synchronization."""
        if self._state != "complete" or self._stack or not self._records:
            if self._result is not None:
                return self._result
            raise RuntimeError("A complete detailed inference is required")
        self._cuda.synchronize(self._device)
        summary = _summarize(self._records)
        self._check_counts(summary["components"])
        self._result = summary
        return self._result
