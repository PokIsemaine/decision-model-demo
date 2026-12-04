#!/usr/bin/env python3
"""Audit the frozen split and exact token budgets without loading model weights."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer
from laya.common import build_sequence
from laya.train import to_internal


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/ai_slop/fold-1"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    training = read_rows(args.data / "laya_train.jsonl")
    evaluation = read_rows(args.data / "laya_val.jsonl")
    overlap = {}
    for field in ("reply_id", "post_id", "author_handle"):
        overlap[field] = len(
            {row["meta"][field] for row in training}
            & {row["meta"][field] for row in evaluation}
        )
    if overlap["reply_id"] or overlap["post_id"]:
        raise ValueError(f"evaluation leakage: {overlap}")
    order = list(range(len(training)))
    random.Random(20260922).shuffle(order)
    calibration_indices = set(order[:min(400, int(len(order) * 0.1))])
    calibration = [row for index, row in enumerate(training) if index in calibration_indices]
    gradient = [row for index, row in enumerate(training) if index not in calibration_indices]
    tokenizer = AutoTokenizer.from_pretrained(args.base / "tokenizer", local_files_only=True)
    config = json.loads((args.base / "rl_agent_config.json").read_text())
    budgets = {}
    for limit in (512, 1024):
        truncated = 0
        changed_ids = []
        for row in evaluation:
            question_id, question = next(iter(row["questions"].items()))
            internal = to_internal(question_id, question)
            _, _, stats = build_sequence(
                tokenizer, row["state"], internal, limit,
                config["head_max_len"], return_truncation_stats=True,
            )
            truncated += int(stats["truncated"])
            if stats["truncated"]:
                changed_ids.append(row["meta"]["reply_id"])
        budgets[str(limit)] = {"truncated_rows": truncated, "reply_ids": changed_ids}
    report = {
        "evaluation_overlap": overlap,
        "gradient_rows": len(gradient),
        "calibration_rows": len(calibration),
        "evaluation_rows": len(evaluation),
        "gradient_calibration_shared_posts": len(
            {row["meta"]["post_id"] for row in gradient}
            & {row["meta"]["post_id"] for row in calibration}
        ),
        "evaluation_token_budgets": budgets,
        "base_max_len": config["max_len"],
        "finetune_max_len": 512,
        "scope": "retrospective single-fold pipeline check; no RLCD-only causal claim",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
