"""Dense LongLive rollouts used to observe post-RoPE self-attention Q/K/V."""
import json
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch

from longlive.lora import load_merged_generator
from longlive.wrappers import WanDiffusionWrapper, WanTextEncoder


FRAMES_PER_BLOCK = 3
TOKENS_PER_FRAME = 1560
LOCAL_FRAMES = 12
LATENT_FRAMES = 120
FIRST_FULL_BLOCK = LOCAL_FRAMES // FRAMES_PER_BLOCK
DENOISING_STEPS = (1000, 750, 500, 250)


class DenseTeacher:
    """LongLive-1.3B, raster order, native FA2 and a staged 12-frame KV cache."""

    @torch.no_grad()
    def __init__(self, model_root):
        model_root = Path(model_root).expanduser().resolve()
        manifest = Path(__file__).resolve().parents[2] / "configs/model_files.json"
        required = json.loads(manifest.read_text(encoding="utf-8"))
        # Calibration observes attention before video decoding.
        del required["wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"]
        missing = [path for path in required if not (model_root / path).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing files under {model_root}: {', '.join(missing)}")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Dense calibration needs a CUDA device with BF16 support")
        # Recorded on the original A100 collection workers.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(4)
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        wan_dir = model_root / "wan_models/Wan2.1-T2V-1.3B"
        self.generator = WanDiffusionWrapper(
            wan_dir, timestep_shift=5.0, local_attn_size=LOCAL_FRAMES, sink_size=3,
            token_order="raster", kv_cache_impl="staged",
        )
        load_merged_generator(self.generator, model_root / "Longlive-1.3B/models")
        self.generator.model.num_frame_per_block = FRAMES_PER_BLOCK
        self.generator.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.text_encoder = WanTextEncoder(wan_dir).to(device=self.device, dtype=self.dtype).eval()
        self.layers = len(self.generator.model.blocks)
        if self.layers != 30 or self.generator.model.num_heads != 12 or self.generator.model.dim != 1536:
            raise ValueError("Expected LongLive-1.3B with 30 layers and 12 attention heads")
        self.scheduler = self.generator.scheduler
        timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
        self.steps = timesteps[1000 - torch.tensor(DENOISING_STEPS)]

    def _empty_kv_cache(self):
        # End indices govern staged writes. Each prompt starts with an independent cache.
        shape = (1, LOCAL_FRAMES * TOKENS_PER_FRAME, 12, 128)
        return [
            {
                "k": torch.zeros(shape, dtype=self.dtype, device=self.device),
                "v": torch.zeros(shape, dtype=self.dtype, device=self.device),
                "global_end_index": torch.zeros(1, dtype=torch.long, device=self.device),
                "local_end_index": torch.zeros(1, dtype=torch.long, device=self.device),
            }
            for _ in range(self.layers)
        ]

    @torch.no_grad()
    def rollout(self, prompt, *, seed, last_block, observer):
        """Invoke observer(block1, phase0, layer0, q, k, v) once per full-window attention call."""
        if not FIRST_FULL_BLOCK <= last_block <= LATENT_FRAMES // FRAMES_PER_BLOCK:
            raise ValueError("last_block must be in [4, 40]")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # The short LUT run uses the same first four chunks and subsequent RNG stream
        # as a full 40-chunk generation, so always draw all 120 frames up front.
        noise = torch.randn(1, LATENT_FRAMES, 16, 60, 104, dtype=self.dtype, device=self.device)
        conditions = self.text_encoder([prompt])
        kv_cache = self._empty_kv_cache()
        cross_cache = [{"is_init": False} for _ in range(self.layers)]
        ones = torch.ones(1, FRAMES_PER_BLOCK, dtype=torch.long, device=self.device)
        for block in range(1, last_block + 1):
            start_frame = (block - 1) * FRAMES_PER_BLOCK
            noisy = noise[:, start_frame:start_frame + FRAMES_PER_BLOCK]
            model_args = dict(conditional_dict=conditions, kv_cache=kv_cache, crossattn_cache=cross_cache,
                              current_start=start_frame * TOKENS_PER_FRAME)
            for phase, step in enumerate(self.steps):
                callback = partial(observer, block, phase) if block >= FIRST_FULL_BLOCK else None
                timestep = ones * step
                _, prediction = self.generator(noisy, timestep=timestep, observe_layer=callback, **model_args)
                if phase + 1 < len(self.steps):
                    flattened = prediction.flatten(0, 1)
                    noisy = self.scheduler.add_noise(
                        flattened, torch.randn_like(flattened), self.steps[phase + 1] * ones.flatten(),
                    ).unflatten(0, prediction.shape[:2])
            # Phase 4 updates each layer's persistent KV with the clean latent.
            callback = partial(observer, block, len(self.steps)) if block >= FIRST_FULL_BLOCK else None
            self.generator(prediction, timestep=torch.zeros_like(timestep), observe_layer=callback, **model_args)
