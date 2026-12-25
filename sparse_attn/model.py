"""Load LongLive 1.3B and its LoRA from user-supplied checkpoint directories."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omegaconf import DictConfig


_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEFAULT_CONFIG = _CONFIGS / "longlive.yaml"


def read_calibrated_config(path: str | Path) -> DictConfig:
    """Read the inference YAML and check the trajectory, tile layout and LoRA used for calibration."""
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from omegaconf.errors import OmegaConfBaseException
    from yaml import YAMLError

    path = Path(path).expanduser()
    try:
        config = OmegaConf.load(path)
    except (OSError, UnicodeError, YAMLError, OmegaConfBaseException) as error:
        raise ValueError(f"{path}: expected a readable YAML configuration, got {error}") from error
    if not isinstance(config, DictConfig):
        raise ValueError(f"{path}: expected a YAML mapping at the root, got {config!r}")

    required = {
        "denoising_step_list": [1000, 750, 500, 250],
        "warp_denoising_step": True,
        "num_frame_per_block": 3,
        "context_noise": 0,
        "model_kwargs.local_attn_size": 12,
        "model_kwargs.sink_size": 3,
        "model_kwargs.timestep_shift": 5.0,
        "model_kwargs.token_order": "raster",
        "adapter.rank": 256,
        "adapter.type": "lora",
        "adapter.alpha": 256,
    }
    missing = object()
    # configure_lora_for_model defaults to LoRA and uses the rank as its alpha.
    defaults = {"adapter.type": "lora", "adapter.alpha": required["adapter.rank"]}
    for field, expected in required.items():
        section, separator, key = field.partition(".")
        try:
            parent = config.get(section, missing) if separator else config
            if not isinstance(parent, DictConfig):
                found = "<missing>" if parent is missing else repr(parent)
                raise ValueError(f"{path}: {section} expected a mapping, got {found}")
            actual = parent.get(key if separator else field, defaults.get(field, missing))
            if isinstance(actual, ListConfig):
                actual = list(actual)
        except OmegaConfBaseException as error:
            raise ValueError(f"{path}: {field} expected {expected!r}, could not resolve value: {error}") from error
        if field == "adapter.alpha" and actual is None:
            actual = required["adapter.rank"]
        if isinstance(expected, list):
            matches = (isinstance(actual, list) and all(type(step) is int for step in actual)
                       and actual == expected)
        elif isinstance(expected, float):
            matches = type(actual) in (int, float) and actual == expected
        else:
            matches = type(actual) is type(expected) and actual == expected
        if not matches:
            found = "<missing>" if actual is missing else repr(actual)
            raise ValueError(f"{path}: bundled calibration expects {field} = {expected!r}, got {found}")
    return config


def verify_model_files(model_root: Path, *, verify_hashes: bool = False) -> None:
    """Check all required local files. Optionally verify every byte against the manifest."""
    expected = json.loads((_CONFIGS / "model_files.json").read_text())
    for relative, checksum in expected.items():
        path = Path(model_root) / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty model asset: {path}")
        if verify_hashes:
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != checksum:
                raise ValueError(f"Model SHA256 mismatch: {path}")


def load_model(model_root: Path, frames: int, config_path=None):
    """Build a CUDA BF16 pipeline for a positive multiple of three latent frames."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 3 or frames % 3:
        raise ValueError("frames must be a positive multiple of 3 latent frames")
    config = read_calibrated_config(DEFAULT_CONFIG if config_path is None else config_path)
    config.num_output_frames = frames
    model_root = Path(model_root).expanduser().resolve()
    verify_model_files(model_root)

    import peft
    import torch
    from pipeline import CausalInferencePipeline
    from utils.lora_utils import configure_lora_for_model, merge_lora_for_inference

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("LongLive inference requires a CUDA GPU supporting bfloat16")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wan_dir = model_root / "wan_models/Wan2.1-T2V-1.3B"
    checkpoint_dir = model_root / "Longlive-1.3B/models"
    with torch.no_grad():
        pipeline = CausalInferencePipeline(config, wan_dir)
        checkpoint = torch.load(checkpoint_dir / "longlive_base.pt", map_location="cpu", weights_only=True)
        key = next((k for k in ("generator", "model") if k in checkpoint), None)
        if key is None:
            raise ValueError("LongLive base checkpoint must contain a generator or model state dict")
        pipeline.generator.load_state_dict(checkpoint[key], strict=True)
        del checkpoint

        model = configure_lora_for_model(pipeline.generator.model, "generator", config.adapter, is_main_process=False)
        checkpoint = torch.load(checkpoint_dir / "lora.pt", map_location="cpu", weights_only=True)
        state = checkpoint.get("generator_lora", checkpoint)
        expected = peft.get_peft_model_state_dict(model)
        if state.keys() != expected.keys():
            raise ValueError("The LoRA checkpoint does not match the generator's adapter keys")
        for name, tensor in expected.items():
            if state[name].shape != tensor.shape:
                raise ValueError(f"LoRA tensor shape mismatch for {name}")
        result = peft.set_peft_model_state_dict(model, state)
        if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
            raise ValueError(f"Incomplete LoRA checkpoint: {result}")
        del state, checkpoint, expected
        pipeline.generator.model = merge_lora_for_inference(model, is_main_process=False)
        pipeline.is_lora_enabled = True
        pipeline.to(dtype=torch.bfloat16, device=torch.device("cuda")).eval()
    return pipeline
