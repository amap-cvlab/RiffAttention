# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
# Adapted from the LongLive generator adapter loader for dense calibration.
import peft
import torch


def load_merged_generator(generator, checkpoint_dir):
    """Restore the LongLive generator and merge its rank-256 LoRA on CPU in FP32."""
    checkpoint = torch.load(checkpoint_dir / "longlive_base.pt", map_location="cpu", weights_only=True)
    key = next((key for key in ("generator", "model") if key in checkpoint), None)
    if key is None:
        raise ValueError("Expected a generator or model state dictionary in longlive_base.pt")
    generator.load_state_dict(checkpoint[key], strict=True)
    del checkpoint

    targets = [
        f"blocks.{index}.{name}"
        for index, block in enumerate(generator.model.blocks)
        for name, child in block.named_modules()
        if isinstance(child, torch.nn.Linear)
    ]
    model = peft.get_peft_model(
        generator.model,
        peft.LoraConfig(r=256, lora_alpha=256, lora_dropout=0.0, target_modules=targets),
    )
    checkpoint = torch.load(checkpoint_dir / "lora.pt", map_location="cpu", weights_only=True)
    state = checkpoint.get("generator_lora", checkpoint)
    expected = peft.get_peft_model_state_dict(model)
    if state.keys() != expected.keys():
        raise ValueError("LoRA adapter keys differ from the LongLive generator")
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"Incorrect shape for LoRA tensor {key}")
    result = peft.set_peft_model_state_dict(model, state)
    if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
        raise ValueError(f"Incomplete LoRA adapter: {result}")
    del state, checkpoint, expected
    generator.model = model.merge_and_unload(safe_merge=True)
