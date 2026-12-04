#!/usr/bin/env python3
"""Join per-fold predictions into one out-of-fold file for evaluation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", required=True)
    parser.add_argument("--runs", default="runs", type=Path)
    parser.add_argument("--manifest", default="data/ai_slop/manifest.json", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected = {
        int(item["fold"]): item["val_rows"] for item in manifest["fold_stats"]
    }
    rows = []
    for path in sorted(args.runs.glob(f"ai_slop_{args.route}_fold*/preds.jsonl")):
        fold_rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fold = int(path.parent.name.rsplit("fold", 1)[-1])
        if fold not in expected:
            raise SystemExit(f"unexpected fold directory: {path.parent}")
        if len(fold_rows) != expected[fold]:
            raise SystemExit(
                f"fold {fold} has {len(fold_rows)} predictions; expected {expected[fold]}"
            )
        rows.extend(fold_rows)
    if not rows:
        raise SystemExit(f"no prediction files found for route {args.route}")
    counts = Counter(str(row["reply_id"]) for row in rows)
    duplicates = [reply_id for reply_id, count in counts.items() if count != 1]
    if duplicates:
        raise SystemExit(f"duplicate reply_id values: {duplicates[:5]}")
    observed_folds = Counter(int(row["fold"]) for row in rows)
    if dict(sorted(observed_folds.items())) != dict(sorted(expected.items())):
        raise SystemExit(
            f"fold counts differ from manifest: {dict(observed_folds)} != {expected}"
        )
    if len(rows) != manifest["rows"]:
        raise SystemExit(f"collected {len(rows)} rows; expected {manifest['rows']}")
    expected_ids = {
        reply_id
        for item in manifest["fold_stats"]
        for reply_id in item["val_reply_ids"]
    }
    if set(counts) != expected_ids:
        raise SystemExit("collected reply_ids do not match the manifest validation ids")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} out-of-fold predictions to {args.out}")


if __name__ == "__main__":
    main()
