#!/usr/bin/env python3
"""Build the frozen x-ai-detect AI/human decision fixture and post-level folds."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any


UPSTREAM_COMMIT = "69800df39faefcc3e70222905f71cdf1c02d8420"
QUESTION = (
    "这条 X (Twitter) 回复是否属于 AI Slop：由 AI 自动生成，或由 AI 辅助批量刷互动？"
    "请结合原帖、回复正文、作者名称、handle 和蓝V状态判断。"
)
OPTIONS = ["false: 不是 AI Slop", "true: 是 AI Slop"]


def git_head(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def read_checkout_file(repo: Path, relative_path: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"HEAD:{relative_path}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def load_inputs(
    source: Path, allow_unpinned: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source_head = None
    if (source / ".git").exists():
        head = git_head(source)
        source_head = head
        if head != UPSTREAM_COMMIT and not allow_unpinned:
            raise SystemExit(
                f"x-ai-detect HEAD is {head}; expected {UPSTREAM_COMMIT}. "
                "Check out the pinned commit or pass --allow-unpinned."
            )
        raw_labels = read_checkout_file(source, "dataset/labels.json")
        raw_regression = read_checkout_file(source, "dataset/regression_latest.json")
        raw_prompt = read_checkout_file(source, "anti-xai-ext/prompt_config.json")
    else:
        raw_labels = (source / "dataset/labels.json").read_text(encoding="utf-8")
        raw_regression = (source / "dataset/regression_latest.json").read_text(encoding="utf-8")
        raw_prompt = (source / "anti-xai-ext/prompt_config.json").read_text(encoding="utf-8")
    source_info = {
        "git_head": source_head,
        "inputs": {
            "dataset/labels.json": hashlib.sha256(raw_labels.encode("utf-8")).hexdigest(),
            "dataset/regression_latest.json": hashlib.sha256(
                raw_regression.encode("utf-8")
            ).hexdigest(),
            "anti-xai-ext/prompt_config.json": hashlib.sha256(
                raw_prompt.encode("utf-8")
            ).hexdigest(),
        },
    }
    return json.loads(raw_labels), json.loads(raw_regression), source_info


def build_rows(labels: dict[str, Any], regression: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for source_row in regression["rows"]:
        reply_id = str(source_row["reply_id"])
        if reply_id in seen:
            raise ValueError(f"duplicate reply_id: {reply_id}")
        seen.add(reply_id)
        label = labels.get(reply_id)
        if not label or label.get("decision") != "keep" or not isinstance(label.get("is_ai"), bool):
            continue
        author = source_row["author"]
        state = "\n".join(
            [
                f"回复作者显示名: {author.get('name') or '(空)'}",
                f"回复作者 @handle: @{author.get('handle') or ''}",
                f"蓝V认证: {'是' if author.get('blue_verified') else '否'}",
                f"回复内容: {source_row.get('reply_text') or ''}",
                f"被回复的原帖内容: {source_row.get('post_text') or ''}",
            ]
        )
        post_id = str(source_row["post_url"]).rsplit("/", 1)[-1]
        rows.append(
            {
                "reply_id": reply_id,
                "post_id": post_id,
                "post_url": source_row["post_url"],
                "author_handle": author.get("handle") or "",
                "blue_verified": bool(author.get("blue_verified")),
                "state": state,
                "label": bool(label["is_ai"]),
                "label_note": label.get("note") or "",
                "reply_created_at": source_row.get("reply_created_at"),
            }
        )
    if not rows:
        raise ValueError("no labelled rows after joining labels and regression rows")
    return rows


def assign_folds(rows: list[dict[str, Any]], folds: int, seed: int) -> dict[str, int]:
    by_post: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_post[row["post_url"]].append(row)
    posts = list(by_post)
    post_sizes = [(len(by_post[post]), sum(row["label"] for row in by_post[post])) for post in posts]
    total_rows = sum(size for size, _ in post_sizes)
    total_positive = sum(positive for _, positive in post_sizes)
    target_rows = total_rows / folds
    target_positive = total_positive / folds
    target_posts = len(posts) / folds

    def score(assignment: list[list[int]]) -> float:
        stats = [
            (
                sum(post_sizes[index][0] for index in group),
                sum(post_sizes[index][1] for index in group),
                len(group),
            )
            for group in assignment
        ]
        value = sum((size - target_rows) ** 2 for size, _, _ in stats)
        value += 8 * sum((positive - target_positive) ** 2 for _, positive, _ in stats)
        value += 20 * sum((count - target_posts) ** 2 for _, _, count in stats)
        for size, positive, count in stats:
            value += 1000 * max(0, 35 - size) ** 2
            value += 1000 * max(0, size - 60) ** 2
            value += 1000 * max(0, 5 - positive) ** 2
            value += 1000 * max(0, positive - 22) ** 2
            value += 500 * max(0, 3 - count) ** 2
        return value

    best: tuple[float, list[list[int]]] | None = None
    for restart in range(200):
        rng = random.Random(seed + restart)
        assignment = [[] for _ in range(folds)]
        for index in range(len(posts)):
            assignment[rng.randrange(folds)].append(index)
        current = score(assignment)
        temperature = 100.0
        for _ in range(10000):
            source_fold, target_fold = rng.sample(range(folds), 2)
            if not assignment[source_fold]:
                continue
            index = rng.choice(assignment[source_fold])
            assignment[source_fold].remove(index)
            assignment[target_fold].append(index)
            candidate = score(assignment)
            if candidate <= current or rng.random() < math.exp(
                (current - candidate) / max(temperature, 1e-9)
            ):
                current = candidate
            else:
                assignment[target_fold].remove(index)
                assignment[source_fold].append(index)
            temperature *= 0.9993
        if best is None or current < best[0]:
            best = (current, [list(group) for group in assignment])

    if best is None:
        raise RuntimeError("fold assignment did not run")
    mapping = {}
    for fold_index, group in enumerate(best[1], start=1):
        for post_index in group:
            for row in by_post[posts[post_index]]:
                mapping[row["reply_id"]] = fold_index
    return mapping


def verdict_row(row: dict[str, Any], fold: int) -> dict[str, Any]:
    return {
        "text": row["state"],
        "question": f"{QUESTION}\n\nContext:\n{row['state']}",
        "options": OPTIONS,
        "answer": 1 if row["label"] else 0,
        "qtype": "noul",
        "task": "ai_slop",
        "meta": {
            "question_id": "ai_slop",
            "reply_id": row["reply_id"],
            "post_id": row["post_id"],
            "fold": fold,
            "author_handle": row["author_handle"],
        },
    }


def laya_row(row: dict[str, Any], fold: int) -> dict[str, Any]:
    return {
        "state": row["state"],
        "questions": {
            "ai_slop": {
                "type": "noul",
                "instructions": QUESTION,
            }
        },
        "expected": {"ai_slop": row["label"]},
        "task": "ai_slop",
        "meta": {
            "reply_id": row["reply_id"],
            "post_id": row["post_id"],
            "fold": fold,
            "author_handle": row["author_handle"],
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", default="data/ai_slop", type=Path)
    parser.add_argument("--folds", default=5, type=int)
    parser.add_argument("--seed", default=20261201, type=int)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args()

    labels, regression, source_info = load_inputs(
        args.source.resolve(), args.allow_unpinned
    )
    rows = build_rows(labels, regression)
    counts = {
        "rows": len(rows),
        "positives": sum(row["label"] for row in rows),
        "posts": len({row["post_url"] for row in rows}),
        "authors": len({row["author_handle"] for row in rows}),
    }
    expected_counts = {"rows": 239, "positives": 62, "posts": 23, "authors": 209}
    if counts != expected_counts:
        raise SystemExit(f"unexpected fixture counts: {counts}; expected {expected_counts}")
    mapping = assign_folds(rows, args.folds, args.seed)

    fold_rows: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        fold_rows[mapping[row["reply_id"]]].append(row)

    manifest = {
        "upstream_commit": UPSTREAM_COMMIT,
        "source_info": source_info,
        "source": "x-ai-detect checkout; inputs identified by commit and SHA-256",
        "seed": args.seed,
        "folds_requested": args.folds,
        **counts,
        "question": QUESTION,
        "options": OPTIONS,
        "task_definition": (
            "Compact single-question Noul derived from x-ai-detect; "
            "not a full reproduction of its prompt or thread context."
        ),
        "missing_input_fields": ["has_media"],
        "missing_context_features": ["use_thread_context"],
        "label_note": "human_is_ai is a binary proxy for the AI Slop Noul; no three-way human labels",
        "split_unit": "post_url",
        "fold_stats": [],
    }
    for fold in sorted(fold_rows):
        held_out = fold_rows[fold]
        training = [row for row in rows if mapping[row["reply_id"]] != fold]
        fold_dir = args.out / f"fold-{fold}"
        write_jsonl(
            fold_dir / "ai_slop_train.jsonl",
            [verdict_row(row, mapping[row["reply_id"]]) for row in training],
        )
        write_jsonl(
            fold_dir / "ai_slop_val.jsonl",
            [verdict_row(row, fold) for row in held_out],
        )
        write_jsonl(
            fold_dir / "laya_train.jsonl",
            [laya_row(row, mapping[row["reply_id"]]) for row in training],
        )
        write_jsonl(
            fold_dir / "laya_val.jsonl",
            [laya_row(row, fold) for row in held_out],
        )
        manifest["fold_stats"].append(
            {
                "fold": fold,
                "train_rows": len(training),
                "val_rows": len(held_out),
                "val_positives": sum(row["label"] for row in held_out),
                "val_posts": len({row["post_url"] for row in held_out}),
                "val_reply_ids": [row["reply_id"] for row in held_out],
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "laya_questions.json").write_text(
        json.dumps(
            {"ai_slop": {"type": "noul", "instructions": QUESTION}},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["fold_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
