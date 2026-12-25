"""Prepare the two pinned public calibration lists before loading model weights."""
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "prompts/sources.json").read_text(encoding="utf-8"))
CACHE = ROOT / "prompts/cache"
INFERENCE_LIST = ROOT.parent / "prompts/MovieGenVideoBench_extended.txt"
VIDPROM_RELATIVE = Path("Longlive-1.3B/prompts/vidprom_filtered_extended_switch.txt")


def default_file(group):
    return CACHE / MANIFEST["groups"][group]["file"]


def _check(data, expected, label):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Prompt checksum mismatch for {label}. Check the pinned version in "
                         "calibration/prompts/sources.json or select a custom prompt file.")


def _source_lines(name, model_root):
    spec = MANIFEST["sources"][name]
    prefix = spec.get("prefix_bytes")
    size = prefix or spec["bytes"]
    local = INFERENCE_LIST if name == "moviegen" else model_root / VIDPROM_RELATIVE
    read_size = size if prefix else size + 1
    if local.is_file():
        with local.open("rb") as stream:
            data = stream.read(read_size)
        label = local
    else:
        # Hugging Face's full VidProM list is ~131 MB. Only its first 80 lines are used.
        label = spec["url"]
        request = Request(label)
        if prefix:
            request.add_header("Range", f"bytes=0-{prefix - 1}")
        print(f"Preparing {name} calibration prompts...", file=sys.stderr, flush=True)
        try:
            with urlopen(request, timeout=30) as stream:
                # Bound reads even if a server ignores the Range header.
                data = stream.read(read_size)
        except (OSError, HTTPException) as exc:
            raise ValueError(f"Could not download {name} from {label}: {exc}. "
                             "See calibration/README.md for offline setup.") from exc
    _check(data, spec["sha256"], label)
    return data.decode("utf-8-sig").splitlines()


def _assemble(spec, sources, model_root):
    texts = []
    for part in spec["parts"]:
        name = part["source"]
        if name not in sources:
            sources[name] = _source_lines(name, model_root)
        lines = sources[name]
        rows = part["lines"] if "lines" in part else range(part["first"], part["last"] + 1)
        for row in rows:
            if not 1 <= row <= len(lines) or not lines[row - 1].strip():
                raise ValueError(f"Missing {name} prompt at line {row}")
            texts.append(lines[row - 1].strip())
    return ("\n".join(texts) + "\n").encode("utf-8")


def _verified_list(data, spec, label):
    _check(data, spec["sha256"], label)
    texts = data.decode("utf-8").splitlines()
    if len(texts) != spec["count"] or not all(texts):
        raise ValueError(f"Expected {spec['count']} nonempty prompts in {label}")
    return texts


def public_list(group, sources, model_root):
    """Verify an existing cache or atomically publish one verified list."""
    spec = MANIFEST["groups"][group]
    path = default_file(group)
    if path.is_symlink():
        raise ValueError(f"Expected a regular file at {path}")
    if path.exists():
        return _verified_list(path.read_bytes(), spec, path)
    data = _assemble(spec, sources, model_root)
    texts = _verified_list(data, spec, group)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".prepare-") as tmp:
        pending = Path(tmp) / path.name
        pending.write_bytes(data)
        if path.exists() or path.is_symlink():
            return _verified_list(path.read_bytes(), spec, path)
        pending.replace(path)
    return texts
