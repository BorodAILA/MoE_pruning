"""Паспорт запуска для RUNS.md: команда, commit, версии, карта, время."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _git(*args: str) -> str:
    try:
        return subprocess.run(("git", *args), cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def save_run_info(out: Path, args, **extra) -> None:
    import torch

    versions = {}
    for package in ("torch", "transformers", "datasets", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    info = {
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "versions": versions,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        **extra,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
