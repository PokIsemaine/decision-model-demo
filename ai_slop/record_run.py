#!/usr/bin/env python3
"""Write a provenance and observability manifest for one Laya run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command(argv: list[str]) -> str | None:
    try:
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--train-data", required=True, type=Path)
    parser.add_argument("--eval-data", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tracked = [
        args.train_data,
        args.eval_data,
        root / "data/ai_slop/manifest.json",
        root / "data/ai_slop/laya_questions.json",
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    packages = {}
    for name in ("torch", "transformers", "datasets", "laya"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": command(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "base_path": str(args.base),
        "base_model_revision": os.environ.get("LAYA_REVISION"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "gpu": command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "environment": {key: os.environ.get(key) for key in (
            "EPOCHS", "MICRO_BATCH", "GRAD_ACCUM", "MAX_LEN", "LOSS", "LAYA_REVISION", "HF_HOME", "RUN_ROOT"
        )},
        "files": {str(path.relative_to(root) if path.is_relative_to(root) else path): digest(path) for path in tracked},
        "outputs": {str(path.relative_to(args.out)): digest(path) for path in args.out.rglob("*") if path.is_file()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
