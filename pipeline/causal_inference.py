# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
# Modified for single-GPU, LUT-routed LongLive inference.
from contextlib import nullcontext
from typing import List
import torch
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class CausalInferencePipeline(torch.nn.Module):
    def __init__(self, args, model_dir):
        super().__init__()
        self.generator = WanDiffusionWrapper(model_dir, **args.model_kwargs)
        self.text_encoder = WanTextEncoder(model_dir)
        self.vae = WanVAEWrapper(model_dir)

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.scheduler
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # hard code for Wan2.1-T2V-1.3B
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.local_attn_size = args.model_kwargs.local_attn_size
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    @torch.no_grad()
    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        return_latents: bool = False,
        *,
        temporal_scope=None,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            return_latents (bool): Whether to return the latents.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, 4 * num_output_frames - 3, 3, height * 8, width * 8).
                It is normalized to be in the range [0, 1].
        """
        batch_size, num_output_frames, num_channels, height, width = noise.shape
        assert num_output_frames % self.num_frame_per_block == 0
        num_blocks = num_output_frames // self.num_frame_per_block

        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        kv_cache_size = self.local_attn_size * self.frame_seq_length
        self._initialize_kv_cache(
            batch_size=batch_size,
            dtype=noise.dtype,
            device=noise.device,
            kv_cache_size_override=kv_cache_size
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size,
            dtype=noise.dtype,
            device=noise.device
        )

        current_start_frame = 0
        self.generator.model.local_attn_size = self.local_attn_size
        self._set_all_modules_max_attention_size(self.local_attn_size)

        profiler = getattr(self, "_detailed_profiler", None)
        if profiler is not None:
            if temporal_scope is not None:
                raise ValueError("Run diffusion timing and detailed profiling in separate trials")
            temporal_scope = profiler.span("temporal_loop")
        with temporal_scope if temporal_scope is not None else nullcontext():
            all_num_frames = [self.num_frame_per_block] * num_blocks
            for block, current_num_frames in enumerate(all_num_frames):
                if profiler is None:
                    self._denoise_block(noise, conditional_dict, output, current_start_frame, current_num_frames)
                    current_start_frame += current_num_frames
                else:
                    with profiler.span("temporal_block", block=block):
                        self._denoise_block(noise, conditional_dict, output, current_start_frame, current_num_frames)
                        current_start_frame += current_num_frames

        video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
        with profiler.span("vae_normalization") if profiler is not None else nullcontext():
            video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return video, output.to(noise.device)
        else:
            return video

    def _denoise_block(self, noise, conditional_dict, output, current_start_frame, current_num_frames):
        """Run four denoising steps and one clean-context cache update."""
        batch_size = noise.shape[0]
        noisy_input = noise[
            :, current_start_frame:current_start_frame + current_num_frames]

        for index, current_timestep in enumerate(self.denoising_step_list):

            timestep = torch.ones(
                [batch_size, current_num_frames],
                device=noise.device,
                dtype=torch.int64) * current_timestep

            if index < len(self.denoising_step_list) - 1:
                _, denoised_pred = self.generator(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )
                next_timestep = self.denoising_step_list[index + 1]
                noisy_input = self.scheduler.add_noise(
                    denoised_pred.flatten(0, 1),
                    torch.randn_like(denoised_pred.flatten(0, 1)),
                    next_timestep * torch.ones(
                        [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                ).unflatten(0, denoised_pred.shape[:2])
            else:
                _, denoised_pred = self.generator(
                    noisy_image_or_video=noisy_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )
        # Commit this block's denoised latents before updating the next K/V window.
        output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred.to(output.device)
        # The fifth generator call at timestep zero updates the clean-context cache.
        context_timestep = torch.ones_like(timestep) * self.args.context_noise
        self.generator(
            noisy_image_or_video=denoised_pred,
            conditional_dict=conditional_dict,
            timestep=context_timestep,
            kv_cache=self.kv_cache1,
            crossattn_cache=self.crossattn_cache,
            current_start=current_start_frame * self.frame_seq_length,
        )

    def _initialize_kv_cache(self, batch_size, dtype, device, kv_cache_size_override: int | None = None):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        # Determine cache size
        if kv_cache_size_override is not None:
            kv_cache_size = kv_cache_size_override
        else:
            if self.local_attn_size != -1:
                # Local attention: cache only needs to store the window
                kv_cache_size = self.local_attn_size * self.frame_seq_length
            else:
                # Global attention: default cache for 21 frames (backward compatibility)
                kv_cache_size = 32760

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                # Coordinates are consumed and updated only by host-side cache
                # bookkeeping. Keep their existing Tensor API without D2H reads.
                "global_end_index": torch.tensor([0], dtype=torch.long, device='cpu'),
                "local_end_index": torch.tensor([0], dtype=torch.long, device='cpu')
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache

    def _set_all_modules_max_attention_size(self, local_attn_size):
        for module in self.generator.model.modules():
            if hasattr(module, 'max_attention_size'):
                module.max_attention_size = local_attn_size * self.frame_seq_length
