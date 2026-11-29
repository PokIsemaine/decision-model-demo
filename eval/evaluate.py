#!/usr/bin/env python3
"""Evaluate per-decision predictions with accuracy, ECE and selective risk."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def top_label_ece(rows: list[dict], bins: int = 10) -> float:
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for row in rows:
        conf = min(max(float(row["conf"]), 0.0), 1.0)
        index = min(int(conf * bins), bins - 1)
        buckets[index].append((conf, int(row["pred"] == row["gold"])))

    total = len(rows)
    if total == 0:
        return 0.0
    value = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        bucket_conf = mean(item[0] for item in bucket)
        bucket_acc = mean(item[1] for item in bucket)
        value += len(bucket) / total * abs(bucket_conf - bucket_acc)
    return value


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    hits = [int(row["pred"] == row["gold"]) for row in rows]
    result = {
        "n": n,
        "accuracy": mean(hits) if hits else None,
        "ece": top_label_ece(rows),
        "coverage": {},
    }
    for threshold in (0.5, 0.7, 0.9):
        covered = [
            (row, hit)
            for row, hit in zip(rows, hits)
            if float(row["conf"]) >= threshold
        ]
        result["coverage"][str(threshold)] = {
            "n": len(covered),
            "coverage": len(covered) / n if n else None,
            "risk": 1.0 - mean(hit for _, hit in covered) if covered else None,
        }
    return result


def markdown(summary: dict) -> str:
    lines = [
        "| slice | n | accuracy | ECE | coverage@0.7 | risk@0.7 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    slices = [("all", summary)]
    slices += sorted(summary.get("by_task", {}).items())
    for name, item in slices:
        coverage = item["coverage"]["0.7"]
        lines.append(
            "| {name} | {n} | {acc} | {ece} | {cov} | {risk} |".format(
                name=name,
                n=item["n"],
                acc="n/a" if item["accuracy"] is None else f"{item['accuracy']:.4f}",
                ece=f"{item['ece']:.4f}",
                cov="n/a" if coverage["coverage"] is None else f"{coverage['coverage']:.4f}",
                risk="n/a" if coverage["risk"] is None else f"{coverage['risk']:.4f}",
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.preds).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_task[str(row.get("task", "unknown"))].append(row)

    summary = summarize(rows)
    summary["by_task"] = {
        task: summarize(task_rows) for task, task_rows in sorted(by_task.items())
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    table = markdown(summary)
    if args.markdown:
        markdown_path = Path(args.markdown)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
