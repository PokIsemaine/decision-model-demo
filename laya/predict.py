#!/usr/bin/env python3
"""Dump per-decision predictions from a Laya checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import laya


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
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default="data/generated/laya_val.jsonl")
    parser.add_argument("--out", default="runs/laya_rlcd/preds.jsonl")
    parser.add_argument("--questions")
    parser.add_argument("--max-len", type=int)
    args = parser.parse_args()

    checkpoint = Path(args.ckpt)
    agent = laya.load(str(checkpoint), vegaml=False)
    if args.max_len is not None:
        if args.max_len <= 0:
            raise ValueError("--max-len must be positive")
        agent.cfg["max_len"] = args.max_len
    if args.questions:
        questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    else:
        questions = json.loads((checkpoint / "questions.json").read_text(encoding="utf-8"))

    out_rows = []
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        answers = agent.predict(row["state"], questions)["answers"]
        for qid, question in questions.items():
            keys = option_keys(question)
            answer = answers[qid]
            if question["type"] == "noul":
                p_true = float(answer["noul"])
                probs = [1.0 - p_true, p_true]
            else:
                probs_dict = answer["probabilities"]
                probs = [float(probs_dict.get(key, 0.0)) for key in keys]
            pred = max(range(len(probs)), key=probs.__getitem__)
            meta = row.get("meta") or {}
            out_rows.append(
                {
                    "task": row.get("task", f"ticket_{qid}"),
                    "question_id": qid,
                    "reply_id": meta.get("reply_id"),
                    "post_id": meta.get("post_id"),
                    "fold": meta.get("fold"),
                    "gold": gold_index(question, row["expected"][qid]),
                    "pred": pred,
                    "conf": probs[pred],
                    "probs": probs,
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
