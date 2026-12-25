"""Time exactly one inference with the selected measurement scope."""
import math
from time import perf_counter


class _SynchronizedWallTimer:
    def __init__(self, device):
        self.device = device
        self.start = None
        self.seconds = None

    def __enter__(self):
        import torch

        if self.start is not None:
            raise RuntimeError("A timing interval may execute only once")
        torch.cuda.synchronize(self.device)
        self.start = perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            import torch

            torch.cuda.synchronize(self.device)
            self.seconds = perf_counter() - self.start

    def elapsed(self):
        if self.seconds is None or not math.isfinite(self.seconds) or self.seconds <= 0:
            raise RuntimeError("The selected CUDA workload did not complete a valid timing interval")
        return self.seconds


def run_profiled_inference(pipeline, controller, blocks, profile, *, noise, text_prompts):
    """Run a prepared pipeline once and return its CUDA video and timing report.

    The caller prepares noise and routing before the call and validates or encodes
    the result afterward. Independent invocations can measure the same prompt
    under different scopes.
    """
    if profile not in ("e2e", "diffusion", "detailed"):
        raise ValueError("profile must be e2e, diffusion, or detailed")
    timer = _SynchronizedWallTimer(noise.device)
    inputs = dict(noise=noise, text_prompts=text_prompts, return_latents=False)
    report = {}
    if profile == "e2e":
        with timer:
            video = pipeline.inference(**inputs)
        report["boundary"] = "Full inference from text encoding through VAE decoding and output normalization"
        report["clean_e2e_wall_seconds"] = timer.elapsed()
    elif profile == "diffusion":
        video = pipeline.inference(**inputs, temporal_scope=timer)
        report["boundary"] = "Full temporal loop after cache initialization and before VAE decoding"
        report["diffusion_wall_seconds"] = timer.elapsed()
    else:
        from .profiling import DetailedProfiler

        with DetailedProfiler(pipeline, controller, blocks) as profiler:
            with timer:
                video = pipeline.inference(**inputs)
        report = profiler.report()
        report["boundary"] = "Full inference with component timing enabled"
    report.update(mode=profile, seconds=timer.elapsed(),
                  clock="host perf_counter with CUDA synchronization at both boundaries")
    return video, report
