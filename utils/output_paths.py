"""Create a literal output directory or reserve a unique timestamped run directory."""
from itertools import count
from pathlib import Path


def reserve_run_directory(path, started):
    path = Path(path)
    if "{timestamp}" not in str(path):
        path.mkdir(parents=True, exist_ok=True)
        return path
    base = Path(str(path).replace("{timestamp}", started.strftime("%Y%m%d_%H%M%S")))
    for index in count():
        directory = base if index == 0 else base.with_name(f"{base.name}_{index:02d}")
        try:
            directory.mkdir(parents=True)
            return directory
        except FileExistsError:
            continue
