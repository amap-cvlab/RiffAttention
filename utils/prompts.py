"""Read an ordered UTF-8 prompt list, one non-empty line per prompt."""
from hashlib import sha256
from http.client import HTTPException
from io import StringIO
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "MovieGenVideoBench_extended.txt"
_DEFAULT_URL = (
    "https://raw.githubusercontent.com/guandeh17/Self-Forcing/"
    "33593df3e81fa3ec10239271dd2c100facac6de1/prompts/MovieGenVideoBench_extended.txt"
)
_DEFAULT_SHA256 = "50293c2717c8f2df5773154d4680c74e636ecb08eb4fe13cdce7357d0ab9d121"


def _verified_bytes(stream, source):
    # The pinned text is 657,775 bytes. Bound reads from both disk and the network.
    data = stream.read(657775 + 1)
    if sha256(data).hexdigest() != _DEFAULT_SHA256:
        raise ValueError(f"Default prompt list checksum mismatch: {source}. "
                         "See prompts/README.md or select a different file with --prompt-file.")
    return data


def _default_prompt_stream(path):
    """Read the pinned benchmark from disk, downloading it once if needed."""
    try:
        with path.open("rb") as local:
            data = _verified_bytes(local, path)
    except FileNotFoundError:
        if path.is_symlink():
            raise ValueError(f"Default prompt file is a broken symlink: {path}")
        print(f"Downloading the default Movie Gen benchmark prompts to {path} ...",
              file=sys.stderr, flush=True)
        try:
            with urlopen(_DEFAULT_URL, timeout=30) as remote:
                data = _verified_bytes(remote, _DEFAULT_URL)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent, prefix=".moviegen-") as folder:
                pending = Path(folder) / path.name
                pending.write_bytes(data)
                if path.exists():
                    # Another process may have prepared the list during the download.
                    with path.open("rb") as local:
                        data = _verified_bytes(local, path)
                else:
                    pending.replace(path)
        except (OSError, HTTPException) as error:
            raise ValueError(f"Could not prepare the default prompt list at {path}: {error}. "
                             "See prompts/README.md or pass --prompt-file TXT or --prompt TEXT.") from error
    return StringIO(data.decode("utf-8-sig"), newline=None)


def validate_prompt_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("prompt_limit must be a positive integer or null (all prompts)")


def read_prompt_file(path, limit=None):
    validate_prompt_limit(limit)
    path = Path(path)
    try:
        if path.resolve() == _DEFAULT_PATH.resolve():
            source = _default_prompt_stream(_DEFAULT_PATH)
        else:
            source = path.open(encoding="utf-8-sig")
        with source as stream:
            lines = (line.strip() for line in stream)
            prompts = list(islice((text for text in lines if text), limit))
    except FileNotFoundError as error:
        raise ValueError(
            f"Prompt file not found: {path}. Check the configured path or pass --prompt-file TXT or --prompt TEXT."
        ) from error
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Could not read prompt file {path}: {error}") from error
    if not prompts:
        raise ValueError(f"Prompt file has no non-empty lines: {path}")
    return prompts
