"""Generate and profile LongLive videos with tile-aligned sparse attention."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

from utils.output_paths import reserve_run_directory
from utils.prompts import read_prompt_file


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, metavar="YAML", required=True,
                        help="Inference YAML, e.g. configs/longlive.yaml.")
    assets = parser.add_mutually_exclusive_group()
    assets.add_argument("--asset-preset", metavar="NAME",
                        help="Override the YAML calibration preset with a name from sparse_attn/data/presets.json.")
    assets.add_argument("--asset-dir", type=Path, metavar="DIR",
                        help="Override the YAML preset with the bundle directory from offline calibration.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt", action="append",
                        help="Override the YAML prompts. Repeat in generation order for more videos.")
    source.add_argument("--prompt-file", metavar="TXT", help="Read prompts from a UTF-8 file, one per line.")
    parser.add_argument("--prompt-limit", type=int, metavar="N", help="Use the first N prompts (0 for all).")
    profiles = ("diffusion", "e2e", "detailed")
    parser.add_argument("--profile", choices=profiles, help="Override the YAML profiling mode.")
    parser.add_argument("--model-root", help="Override the YAML directory containing Longlive-1.3B/ and wan_models/.")
    parser.add_argument("--output", help="Override the YAML output directory or specify an MP4 filename.")
    parser.add_argument("--latent-frames", type=int, help="Override the YAML length (multiple of 3 in [3, 120]).")
    parser.add_argument("--seed", type=int, help="Override the YAML random seed.")
    args = parser.parse_args(argv)
    from sparse_attn.assets import asset_directory
    from sparse_attn.model import DEFAULT_CONFIG, read_calibrated_config
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    args.config = args.config.expanduser().resolve()
    if not args.config.is_file():
        parser.error(f"--config file not found: {args.config}")
    try:
        config = read_calibrated_config(args.config)
        if args.asset_dir is not None:
            args.asset_dir = args.asset_dir.expanduser().resolve()
            if not (args.asset_dir / "manifest.json").is_file():
                parser.error(f"--asset-dir must point to the bundle directory containing manifest.json: {args.asset_dir}")
        else:
            if args.asset_preset is None:
                args.asset_preset = config.get("asset_preset", "default")
            args.asset_dir = asset_directory(args.asset_preset)
            args.asset_preset = args.asset_dir.name
        # Older configs can inherit individual run settings from the experiment YAML.
        defaults = None
        for key in ("model_root", "output", "latent_frames", "seed", "profile"):
            value = getattr(args, key)
            base = Path.cwd()
            if value is None:
                if key in config.keys():
                    value, base = config[key], args.config.parent
                else:
                    if defaults is None:
                        defaults = read_calibrated_config(DEFAULT_CONFIG)
                    value, base = defaults[key], DEFAULT_CONFIG.parent
            if key in ("model_root", "output"):
                if not isinstance(value, str) or not value.strip():
                    parser.error(f"{key} must be a non-empty path")
                value = (base / Path(value).expanduser()).resolve()
            setattr(args, key, value)
        if args.prompt_limit is None:
            args.prompt_limit = config.get("prompt_limit")
        if args.prompt_limit is None:  # Older inference YAMLs used null for all prompts.
            args.prompt_limit = 0
        if type(args.prompt_limit) is not int or args.prompt_limit < 0:
            parser.error("prompt_limit must be a non-negative integer (0 for all prompts)")
        limit = args.prompt_limit or None
        if args.prompt is None:
            base = Path.cwd()
            if args.prompt_file is None:
                args.prompt_file = config.get("prompt_file")
                base = args.config.parent
            if args.prompt_file is not None:
                if not isinstance(args.prompt_file, str) or not args.prompt_file.strip():
                    parser.error("prompt_file must be a non-empty path or null")
                args.prompt_file = (base / Path(args.prompt_file).expanduser()).resolve()
                args.prompt = read_prompt_file(args.prompt_file, limit)
            else:
                # Treat inline prompt text literally, including any ${...} in the text.
                prompts = OmegaConf.to_container(config, resolve=False).get("prompts")
                args.prompt = [prompts] if isinstance(prompts, str) else prompts
    except (ValueError, OmegaConfBaseException) as error:
        parser.error(str(error))

    if type(args.latent_frames) is not int or not 3 <= args.latent_frames <= 120 or args.latent_frames % 3:
        parser.error("latent_frames (--latent-frames) must be a multiple of 3 between 3 and 120")
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        parser.error("seed must be an integer between 0 and 4294967295")
    if args.profile not in profiles:
        parser.error(f"profile must be one of {', '.join(profiles)}")
    if (not isinstance(args.prompt, list) or not args.prompt
            or any(not isinstance(p, str) or not p.strip() for p in args.prompt)):
        parser.error(f"Supply a prompt_file, --prompt, or non-empty prompts in {args.config}")
    args.prompt = args.prompt[:limit]
    return args


def prepare_output(path, started):
    """Reserve the run directory before warmup, even when runs start in the same second."""
    is_mp4 = path.suffix.lower() == ".mp4"
    directory = path.parent if is_mp4 else path
    directory = reserve_run_directory(directory, started)
    return directory / path.name.replace("{timestamp}", started.strftime("%Y%m%d_%H%M%S")) if is_mp4 else directory


def load_pipeline(model_root, latent_frames, config_path=None, *, asset_preset=None, asset_dir=None):
    from sparse_attn.assets import load_assets, load_custom_assets
    from sparse_attn.model import DEFAULT_CONFIG, load_model, read_calibrated_config
    if asset_dir is not None:
        if asset_preset is not None:
            raise ValueError("Choose either asset_dir or asset_preset")
        print("Verifying custom attention assets...", flush=True)
        assets = load_custom_assets(asset_dir)
    else:
        if asset_preset is None:
            config = read_calibrated_config(config_path or DEFAULT_CONFIG)
            asset_preset = config.get("asset_preset", "default")
        print("Verifying bundled attention assets...", flush=True)
        assets = load_assets(asset_preset)
    print("Loading model weights...", flush=True)
    pipeline = load_model(model_root, latent_frames, config_path)
    print("Initializing sparse attention...", flush=True)
    from sparse_attn.runtime import Controller
    return pipeline, Controller(pipeline, assets, device="cuda", blocks=latent_frames // 3)


def run_prompt(pipeline, controller, blocks, prompt, latent_frames, seed, profile):
    import numpy as np
    import torch
    from sparse_attn.measurement import run_profiled_inference

    pipeline.kv_cache1 = None
    pipeline.crossattn_cache = None
    pipeline.vae.model.clear_cache()
    controller.begin()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        noise = torch.randn(1, latent_frames, 16, 60, 104, device="cuda", dtype=torch.bfloat16)
        video, report = run_profiled_inference(pipeline, controller, blocks, profile,
                                               noise=noise, text_prompts=[prompt])
    report["routing"] = controller.validate()
    expected = (1, latent_frames * 4 - 3, 3, 480, 832)
    if tuple(video.shape) != expected or not torch.isfinite(video).all().item():
        raise RuntimeError("The decoder returned an unexpected video shape or non-finite values")
    return video, report


def generate(prompt, model_root, latent_frames, seed, *, config_path=None, asset_dir=None):
    """Generate a single video and return its routing counts (Python API)."""
    pipeline, controller = load_pipeline(model_root, latent_frames, config_path, asset_dir=asset_dir)
    try:
        video, report = run_prompt(pipeline, controller, latent_frames // 3, prompt,
                                   latent_frames, seed, "diffusion")
        return video, report["routing"]
    finally:
        controller.close()
        pipeline.vae.model.clear_cache()


# The PyAV encode and flush loops follow torchvision.io.write_video (BSD-3-Clause).
# Upstream copyright: Copyright (c) Soumith Chintala 2016, All rights reserved.
def save_video(path, video):
    import av
    import torch
    from av.video.frame import PictureType

    pixels = (video[0].permute(0, 2, 3, 1).float().cpu() * 255).round().clamp(0, 255).to(torch.uint8).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".video-", suffix=".mp4", delete=False) as file:
        temporary = Path(file.name)
    try:
        with av.open(str(temporary), mode="w") as container:
            stream = container.add_stream("libx264", rate=16)
            stream.width = pixels.shape[2]
            stream.height = pixels.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast", "threads": "2"}
            for rgb in pixels:
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pict_type = PictureType.NONE
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    started = datetime.now()
    args = parse_args(argv)
    from sparse_attn.profile_output import print_profile

    model_root = args.model_root
    output = prepare_output(args.output, started)
    print(f"Config: {args.config}", flush=True)
    print(f"Model root: {model_root}", flush=True)
    if args.asset_preset is None:
        source = dict(asset_dir=args.asset_dir)
        print("Asset source: custom calibration bundle", flush=True)
    else:
        source = dict(asset_preset=args.asset_preset)
        print(f"Asset preset: {args.asset_preset}", flush=True)
    print(f"Asset directory: {args.asset_dir}", flush=True)
    print(f"Output: {output}", flush=True)
    if args.prompt_file is not None:
        print(f"Prompt file: {args.prompt_file}", flush=True)
    print(f"Prompts: {len(args.prompt)}", flush=True)
    print(f"Latent frames: {args.latent_frames} | Seed: {args.seed} | Profile: {args.profile}", flush=True)
    try:
        pipeline, controller = load_pipeline(model_root, args.latent_frames, args.config, **source)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    def run(prompt):
        return run_prompt(pipeline, controller, args.latent_frames // 3, prompt,
                          args.latent_frames, args.seed, args.profile)

    try:
        for index in (1, 2):
            print(f"Warmup {index}/2 [{args.profile}]", flush=True)
            run(args.prompt[0])

        total = len(args.prompt)
        for index, prompt in enumerate(args.prompt, 1):
            print(f"Generating {index}/{total} [{args.profile}]: {prompt}", flush=True)
            video, report = run(prompt)
            if output.suffix.lower() != ".mp4":
                path = output / f"video_{index:03d}.mp4"
            elif total > 1:
                path = output.with_name(f"{output.stem}_{index:03d}{output.suffix}")
            else:
                path = output
            save_video(path, video)
            routing = report["routing"]
            print(f"Saved {path} ({video.shape[1]} frames, 16 fps; "
                  f"{routing['dense_attention_calls']} dense and "
                  f"{routing['sparse_attention_calls']} sparse self-attention calls)", flush=True)
            print_profile(args.profile, report)
            sys.stdout.flush()
            del video, report
    finally:
        controller.close()
        pipeline.vae.model.clear_cache()


if __name__ == "__main__":
    main()
