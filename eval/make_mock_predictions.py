#!/usr/bin/env python3
"""Create deterministic mock predictions for an evaluator smoke test."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def option_keys(question: dict) -> list[str]:
    if question["type"] == "choice":
        return list(question["criteria"].keys())
    if question["type"] == "noul":
        return ["false", "true"]
    if question["type"] == "score":
        return [str(i) for i in range(len(question["criteria"]))]
    raise ValueError(f"unsupported question type: {question['type']}")


def gold_index(question: dict, expected) -> int:
    keys = option_keys(question)
    if question["type"] == "choice":
        return keys.index(str(expected))
    if question["type"] == "noul":
        return int(bool(expected))
    return keys.index(str(expected))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/generated/laya_val.jsonl")
    parser.add_argument("--out", default="results/mock_preds.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_rows = []
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for qid, question in row["questions"].items():
            keys = option_keys(question)
            gold = gold_index(question, row["expected"][qid])
            correct = rng.random() < 0.75
            pred = gold if correct else rng.choice(
                [i for i in range(len(keys)) if i != gold]
            )
            conf = rng.uniform(0.70, 0.95) if correct else rng.uniform(0.35, 0.70)
            probs = [0.0] * len(keys)
            probs[pred] = conf
            remaining = 1.0 - conf
            other = [i for i in range(len(keys)) if i != pred]
            for index in other[:-1]:
                value = remaining * rng.uniform(0.2, 0.8)
                probs[index] = value
                remaining -= value
            probs[other[-1]] = max(remaining, 0.0)
            out_rows.append(
                {
                    "task": f"ticket_{qid}",
                    "gold": gold,
                    "pred": pred,
                    "conf": conf,
                    "probs": probs,
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows)} mock decisions to {out}")


if __name__ == "__main__":
    main()
