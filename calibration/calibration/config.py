"""Read the scientific settings and the ordered prompt texts before loading CUDA."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path

import yaml

from . import prompts


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/tile_aligned.yaml"
GROUPS = ("calibration", "profiling")
RELEASE_METHOD = dict(tau_cal=0.90, tau_reuse=0.80, tau_dyn=0.90, tau_iou=0.70, dynamic_atol=2e-6)
# Identities of the ordered, nonempty prompt lines (one trailing newline).
RELEASE_PROMPTS = ("fa0e215deebcf52a298909ff7950e4b20b7d83443dc787b287cc5b26b210347b",
                   "637f5c2f9bc09284202cb60c2fd961b60042b8ac39b1eeeb9e95ba1d158e93bb")


def prompt_digest(texts):
    return sha256(("\n".join(texts) + "\n").encode("utf-8")).hexdigest()


def mapping(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"Expected {name} fields: {', '.join(sorted(keys))}")
    return value


def configured_path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a path, found {value!r}")
    return (base / Path(value).expanduser()).resolve()


def read_prompts(path, limit, *, group, sources, model_root):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("prompt_limit must be a positive integer or null")
    if path == prompts.default_file(group).resolve():
        return prompts.public_list(group, sources, model_root)[:limit]
    with path.open(encoding="utf-8-sig") as stream:
        lines = (line.strip() for line in stream)
        texts = list(islice((text for text in lines if text), limit))
    if not texts:
        raise ValueError(f"No prompts found in {path}")
    return texts


@dataclass
class Config:
    model_root: Path
    output: Path
    seed: int
    last_block: int
    method: dict
    calibration: list
    profiling: list

    @property
    def prompt_set(self):
        digests = (prompt_digest(self.calibration), prompt_digest(self.profiling))
        if digests == RELEASE_PROMPTS:
            return "paper"
        if digests == tuple(prompts.MANIFEST["groups"][g]["sha256"] for g in GROUPS):
            return "public"
        return "custom"

    @property
    def published_recipe(self):
        return (self.seed == 0 and self.last_block == 40 and self.method == RELEASE_METHOD
                and self.prompt_set == "paper")


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description="Build six tile-aligned assets from LongLive weights and prompts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prepare-prompts-only", action="store_true",
                        help="Prepare and verify prompt lists without loading weights or CUDA.")
    parser.add_argument("--model-root")
    parser.add_argument("--output", help="Output directory; {timestamp} expands to the local start time.")
    for group in GROUPS:
        parser.add_argument(f"--{group}-prompt-file")
        parser.add_argument(f"--{group}-prompt-limit", type=int)
    args = parser.parse_args(argv)
    path = args.config.expanduser().resolve()
    try:
        raw = mapping(yaml.safe_load(path.read_bytes()),
                      ("model_root", "output", "seed", "last_block", "prompts", "method"), "config")
        def path_option(key):
            override = getattr(args, key)
            return (configured_path(raw[key], path.parent) if override is None
                    else configured_path(override, Path.cwd()))

        model_root = path_option("model_root")
        groups = mapping(raw["prompts"], GROUPS, "prompts")
        texts = {}
        sources = {}
        for name in GROUPS:
            settings = mapping(groups[name], ("prompt_file", "prompt_limit"), f"prompts.{name}")
            filename = getattr(args, name + "_prompt_file")
            limit = getattr(args, name + "_prompt_limit")
            source = (configured_path(settings["prompt_file"], path.parent) if filename is None
                      else configured_path(filename, Path.cwd()))
            texts[name] = read_prompts(source, settings["prompt_limit"] if limit is None else limit,
                                       group=name, sources=sources, model_root=model_root)
        seed, last = raw["seed"], raw["last_block"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer from 0 to 4294967295")
        if type(last) is not int or not 4 <= last <= 40:
            raise ValueError("last_block must be an integer from 4 to 40")
        method = mapping(raw["method"], RELEASE_METHOD, "method")
        if (any(type(v) not in (float, int) or not 0 <= v <= 1 for v in method.values()) or
                method["tau_cal"] == 0 or method["tau_dyn"] <= method["dynamic_atol"]):
            raise ValueError("Thresholds must be in [0,1] with tau_cal > 0 and tau_dyn > dynamic_atol")
        cfg = Config(model_root, path_option("output"), seed, last, method, **texts)
        if args.prepare_prompts_only:
            print(f"Prompt set: {cfg.prompt_set}")
            for name, lines in texts.items():
                print(f"{name}: {len(lines)} prompts, SHA-256 {prompt_digest(lines)}")
            parser.exit()
        return cfg
    except (OSError, UnicodeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"{path}: {error}")
