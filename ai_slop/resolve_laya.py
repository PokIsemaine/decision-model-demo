#!/usr/bin/env python3
"""Resolve the experiment's fixed base checkpoint, or an explicit local path."""

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    base = os.environ.get("LAYA_BASE", "convaiinnovations/laya-multilingual")
    if Path(base).is_dir():
        print(Path(base).resolve())
        return
    revision = os.environ.get("LAYA_REVISION", "2ff4decc16921d75e8c311e69d088c68a660a17e")
    if base != "convaiinnovations/laya-multilingual" and "LAYA_REVISION" not in os.environ:
        raise ValueError("a custom model ID requires an explicit LAYA_REVISION")
    print(snapshot_download(repo_id=base, revision=revision, cache_dir=os.environ.get("HF_HOME")))


if __name__ == "__main__":
    main()
