#!/usr/bin/env python3
"""Evaluate binary decision predictions with action, ranking and calibration metrics."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def probability_true(row: dict[str, Any]) -> float:
    probabilities = row.get("probs")
    if isinstance(probabilities, list) and len(probabilities) == 2:
        return float(probabilities[1])
    if "p_true" in row:
        return float(row["p_true"])
    raise ValueError(f"row has no binary probability: {row}")


def binary_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for row in rows:
        predicted = probability_true(row) >= threshold
        actual = bool(row["gold"])
        tp += int(predicted and actual)
        fp += int(predicted and not actual)
        tn += int(not predicted and not actual)
        fn += int(not predicted and actual)
    alert_count = tp + fp
    precision = tp / alert_count if alert_count else None
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if alert_count else None
    accuracy = (tp + tn) / len(rows) if rows else 0.0
    return {
        "threshold": threshold,
        "n": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "alerts": alert_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "alert_rate": alert_count / len(rows) if rows else 0.0,
        "miss_rate": fn / (tp + fn) if tp + fn else None,
    }


def ranking_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    positives = sum(int(bool(row["gold"])) for row in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        return {
            "roc_auc": None,
            "pr_auc": None,
            "prevalence": positives / len(rows) if rows else None,
        }

    ordered = sorted(rows, key=probability_true, reverse=True)
    tp = 0
    fp = 0
    previous_recall = 0.0
    average_precision = 0.0
    index = 0
    while index < len(ordered):
        score = probability_true(ordered[index])
        group_tp = group_fp = 0
        while index < len(ordered) and probability_true(ordered[index]) == score:
            if bool(ordered[index]["gold"]):
                group_tp += 1
            else:
                group_fp += 1
            index += 1
        tp += group_tp
        fp += group_fp
        recall = tp / positives
        precision = tp / (tp + fp)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall

    positive_scores = [probability_true(row) for row in rows if bool(row["gold"])]
    negative_scores = [probability_true(row) for row in rows if not bool(row["gold"])]
    wins = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            wins += float(positive > negative) + 0.5 * float(positive == negative)
    return {
        "roc_auc": wins / (len(positive_scores) * len(negative_scores)),
        "pr_auc": average_precision,
        "prevalence": positives / len(rows),
    }


def calibration_metrics(rows: list[dict[str, Any]], bins: int = 10) -> dict[str, float]:
    brier = mean((probability_true(row) - float(bool(row["gold"]))) ** 2 for row in rows)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(bins)]
    for row in rows:
        probability = min(max(probability_true(row), 0.0), 1.0)
        index = min(int(probability * bins), bins - 1)
        buckets[index].append(row)
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        average_probability = mean(probability_true(row) for row in bucket)
        observed_rate = mean(float(bool(row["gold"])) for row in bucket)
        ece += len(bucket) / len(rows) * abs(average_probability - observed_rate)
    return {"ece": ece, "brier": brier}


def selective_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    covered = []
    for row in rows:
        probability = probability_true(row)
        if max(probability, 1.0 - probability) >= threshold:
            covered.append(row)
    errors = sum(
        int((probability_true(row) >= 0.5) != bool(row["gold"])) for row in covered
    )
    return {
        "coverage": len(covered) / len(rows) if rows else 0.0,
        "risk": errors / len(covered) if covered else None,
        "n": len(covered),
    }


def no_skill_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = sum(int(bool(row["gold"])) for row in rows)
    negatives = len(rows) - positives
    prevalence = positives / len(rows) if rows else 0.0
    return {
        "all_human": {
            "accuracy": negatives / len(rows) if rows else 0.0,
            "f1": None,
            "pr_auc": prevalence,
            "brier": prevalence,
        },
        "all_ai": {
            "accuracy": prevalence,
            "f1": 2 * prevalence / (1 + prevalence) if prevalence else 0.0,
        },
    }


def summarize(rows: list[dict[str, Any]], action_threshold: float) -> dict[str, Any]:
    return {
        "ranking": ranking_metrics(rows),
        "calibration": calibration_metrics(rows),
        "argmax_0_5": binary_metrics(rows, 0.5),
        "action": binary_metrics(rows, action_threshold),
        "selective": selective_metrics(rows, action_threshold),
        "no_skill": no_skill_metrics(rows),
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def cluster_bootstrap(
    rows: list[dict[str, Any]], action_threshold: float, samples: int, seed: int
) -> dict[str, list[float]]:
    by_post: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_post[str(row.get("post_id") or row["reply_id"])].append(row)
    posts = list(by_post)
    rng = random.Random(seed)
    observed = {name: [] for name in ("f1", "pr_auc", "roc_auc", "brier", "ece")}
    for _ in range(samples):
        sampled = []
        for _ in posts:
            sampled.extend(by_post[posts[rng.randrange(len(posts))]])
        result = summarize(sampled, action_threshold)
        values = {
            "f1": result["action"]["f1"],
            "pr_auc": result["ranking"]["pr_auc"],
            "roc_auc": result["ranking"]["roc_auc"],
            "brier": result["calibration"]["brier"],
            "ece": result["calibration"]["ece"],
        }
        for name, value in values.items():
            if value is not None and math.isfinite(float(value)):
                observed[name].append(float(value))
    return {
        name: (
            [percentile(values, 0.025), percentile(values, 0.975)]
            if values
            else [None, None]
        )
        for name, values in observed.items()
    }


def fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def markdown(summary: dict[str, Any], title: str) -> str:
    action = summary["action"]
    ranking = summary["ranking"]
    calibration = summary["calibration"]
    baseline = summary["no_skill"]["all_human"]
    lines = [
        f"# {title}",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| n | {action['n']} |",
        f"| positives | {summary['positives']} |",
        f"| all-human accuracy | {baseline['accuracy']:.4f} |",
        f"| all-human PR-AUC / AP | {baseline['pr_auc']:.4f} |",
        f"| all-human Brier | {baseline['brier']:.4f} |",
        f"| Accuracy @0.5 | {summary['argmax_0_5']['accuracy']:.4f} |",
        f"| Alerts @{action['threshold']:.2f} | {action['alerts']} |",
        f"| Alert rate @{action['threshold']:.2f} | {action['alert_rate']:.4f} |",
        f"| Precision @{action['threshold']:.2f} | {fmt(action['precision'])} |",
        f"| Recall @{action['threshold']:.2f} | {action['recall']:.4f} |",
        f"| F1 @{action['threshold']:.2f} | {fmt(action['f1'])} |",
        f"| Miss rate @{action['threshold']:.2f} | {fmt(action['miss_rate'])} |",
        f"| FP / FN @{action['threshold']:.2f} | {action['fp']} / {action['fn']} |",
        f"| PR-AUC / AP | {fmt(ranking['pr_auc'])} |",
        f"| ROC-AUC | {fmt(ranking['roc_auc'])} |",
        f"| Brier | {calibration['brier']:.4f} |",
        f"| ECE | {calibration['ece']:.4f} |",
        "",
        "## Per-fold",
        "",
        "| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fold_key(pair: tuple[str, Any]) -> tuple[int, int, str]:
        name = pair[0]
        return (1, 0, name) if name == "unknown" else (0, int(name), "")

    for fold, item in sorted(summary["by_fold"].items(), key=fold_key):
        action_fold = item["action"]
        lines.append(
            f"| {fold} | {action_fold['n']} | {item['positives']} | {action_fold['alerts']} | "
            f"{fmt(action_fold['precision'])} | {action_fold['recall']:.4f} | "
            f"{fmt(action_fold['miss_rate'])} | {fmt(action_fold['f1'])} | "
            f"{fmt(item['ranking']['pr_auc'])} | {item['calibration']['brier']:.4f} |"
        )
    lines += [
        "",
        "## Cluster bootstrap",
        "",
        "| metric | 95% interval |",
        "|---|---:|",
    ]
    for name, interval in summary["cluster_bootstrap_95"].items():
        lines.append(f"| {name} | [{fmt(interval[0])}, {fmt(interval[1])}] |")
    return "\n".join(lines) + "\n"


def mean_sd(values: list[float]) -> list[float]:
    values = [value for value in values if value is not None and math.isfinite(float(value))]
    if not values:
        return [math.nan, math.nan]
    return [mean(values), stdev(values) if len(values) > 1 else 0.0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--threshold", default=0.65, type=float)
    parser.add_argument("--bootstrap", default=1000, type=int)
    parser.add_argument("--seed", default=20261201, type=int)
    parser.add_argument("--title", default="Decision metrics")
    args = parser.parse_args()

    rows = load_jsonl(args.preds)
    by_fold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_fold[str(row.get("fold", "unknown"))].append(row)
    summary = summarize(rows, args.threshold)
    summary["positives"] = sum(int(bool(row["gold"])) for row in rows)
    summary["by_fold"] = {
        fold: {
            **summarize(fold_rows, args.threshold),
            "positives": sum(int(bool(row["gold"])) for row in fold_rows),
        }
        for fold, fold_rows in by_fold.items()
    }
    summary["fold_mean_sd"] = {
        "f1": mean_sd([item["action"]["f1"] for item in summary["by_fold"].values()]),
        "pr_auc": mean_sd(
            [item["ranking"]["pr_auc"] for item in summary["by_fold"].values()]
        ),
        "brier": mean_sd(
            [item["calibration"]["brier"] for item in summary["by_fold"].values()]
        ),
    }
    summary["cluster_bootstrap_95"] = cluster_bootstrap(
        rows, args.threshold, args.bootstrap, args.seed
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(markdown(summary, args.title), end="")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown(summary, args.title), encoding="utf-8")


if __name__ == "__main__":
    main()
