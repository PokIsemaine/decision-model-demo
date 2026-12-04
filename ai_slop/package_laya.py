#!/usr/bin/env python3
"""Create a content-addressed snapshot of the Laya AI Slop experiment."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "pyproject.toml",
    "uv.lock",
    "REPRODUCE_AI_SLOP.md",
    "ai_slop/LAYA_SNAPSHOT.md",
    "ai_slop/package_laya.py",
    "ai_slop/prepare.py",
    "ai_slop/audit_laya.py",
    "ai_slop/resolve_laya.py",
    "ai_slop/record_run.py",
    "ai_slop/extract_epoch_loss.py",
    "ai_slop/run_laya.sh",
    "ai_slop/run_laya_zeroshot.sh",
    "laya/predict.py",
    "eval/decision_metrics.py",
    "data/ai_slop/manifest.json",
    "data/ai_slop/laya_questions.json",
    "data/ai_slop/fold-1/ai_slop_train.jsonl",
    "data/ai_slop/fold-1/ai_slop_val.jsonl",
    "data/ai_slop/fold-1/laya_train.jsonl",
    "data/ai_slop/fold-1/laya_val.jsonl",
    "runs/laya_protocol_audit.json",
    "runs/ai_slop_laya_fold1/preds.jsonl",
    "runs/ai_slop_laya_fold1/metrics.json",
    "runs/ai_slop_laya_fold1/metrics.md",
    "runs/ai_slop_laya_fold1/train_report.json",
    "runs/ai_slop_laya_zeroshot_fold1/preds.jsonl",
    "runs/ai_slop_laya_zeroshot_fold1/metrics.json",
    "runs/ai_slop_laya_zeroshot_fold1/metrics.md",
]
OPTIONAL_FILES = [
    "runs/ai_slop_laya_fold1/run.log",
    "runs/ai_slop_laya_fold1/hardware.txt",
    "runs/ai_slop_laya_fold1/run_manifest.json",
    "runs/ai_slop_laya_fold1/epoch_loss.json",
]


def add_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    member.mode = 0o755 if name.endswith(".sh") else 0o644
    member.mtime = 0
    archive.addfile(member, io.BytesIO(payload))


def main() -> None:
    names = FILES + [name for name in OPTIONAL_FILES if (ROOT / name).is_file()]
    payloads = {name: (ROOT / name).read_bytes() for name in sorted(names)}
    manifest = {
        "schema_version": 1,
        "scope": "Laya AI Slop fold-1 before/after; metric replay and training inputs",
        "upstream_commit": "69800df39faefcc3e70222905f71cdf1c02d8420",
        "base_model": "convaiinnovations/laya-multilingual",
        "base_model_revision": "2ff4decc16921d75e8c311e69d088c68a660a17e",
        "laya_version": "0.5.6",
        "includes_weights": False,
        "sha256": {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in payloads.items()
        },
    }
    checkpoint = ROOT / "runs/ai_slop_laya_fold1/checkpoint/model.safetensors"
    if checkpoint.is_file():
        with checkpoint.open("rb") as handle:
            manifest["local_checkpoint_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            add_member(archive, "SNAPSHOT.json", manifest_bytes)
            for name, payload in payloads.items():
                add_member(archive, name, payload)
    archive_bytes = output.getvalue()
    digest = hashlib.sha256(archive_bytes).hexdigest()
    output_dir = ROOT / "artifacts"
    output_dir.mkdir(exist_ok=True)
    filename = f"laya-ai-slop-{digest}.tar.gz"
    archive_path = output_dir / filename
    if archive_path.exists() and archive_path.read_bytes() != archive_bytes:
        raise RuntimeError("existing content-addressed archive has different contents")
    archive_path.write_bytes(archive_bytes)
    archive_path.with_name(filename + ".sha256").write_text(f"{digest}  {filename}\n")
    print(archive_path)
    print(f"SHA-256: {digest}")
    print(f"Files: {len(payloads)} plus SNAPSHOT.json; bytes: {len(archive_bytes)}")


if __name__ == "__main__":
    main()
