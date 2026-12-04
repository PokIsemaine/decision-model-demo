#!/usr/bin/env python3
"""Dump per-decision predictions from a Verdict-MQ checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verdict-repo", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--task", default="ticket_demo")
    parser.add_argument("--split", default="val")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-cases", type=int, default=16)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.verdict_repo).resolve()))
    from verdict.mq import VerdictMQ
    from verdict.mq_data import load_split, to_cases

    model = VerdictMQ.from_pretrained(args.ckpt)
    cases = to_cases(load_split(args.task, args.split, args.data_dir))
    if not cases:
        raise SystemExit(f"no cases found in {args.data_dir}/{args.task}_{args.split}.jsonl")

    out_rows = []
    for start in range(0, len(cases), args.batch_cases):
        batch = cases[start : start + args.batch_cases]
        predictions = model.predict([case for case, _ in batch])
        for probability_row, (_, records) in zip(predictions, batch):
            for probs, record in zip(probability_row, records):
                pred = max(range(len(probs)), key=probs.__getitem__)
                out_rows.append(
                    {
                        "task": record.task,
                        "question_id": record.meta.get("question_id"),
                        "reply_id": record.meta.get("reply_id"),
                        "post_id": record.meta.get("post_id"),
                        "fold": record.meta.get("fold"),
                        "gold": record.answer,
                        "pred": pred,
                        "conf": float(probs[pred]),
                        "probs": [float(value) for value in probs],
                    }
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows)} decisions to {out}")


if __name__ == "__main__":
    main()
