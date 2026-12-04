#!/usr/bin/env python3
"""Run a fixed Laya objective and diagnose fitting before and after calibration."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim.optimizer as optimizer_hooks
import laya.train as training

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.decision_metrics import summarize


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def diagnose(checkpoint: Path, train_path: Path, eval_path: Path, out: Path,
             device: torch.device) -> None:
    model, tokenizer, cfg = training.load_checkpoint(str(checkpoint))
    model.to(device).eval()
    train_rows, eval_rows = read_rows(train_path), read_rows(eval_path)
    train_rows, calibration_rows = training.split_calibration(train_rows, 400, 0.1, 20260922)
    splits = {"training": train_rows, "calibration": calibration_rows, "evaluation": eval_rows}
    assert [len(rows) for rows in splits.values()] == [172, 19, 48]
    raw_outcomes = {}
    for split, rows in splits.items():
        items, skipped = training.items_from_rows(tokenizer, rows, 512, cfg["head_max_len"])
        if skipped or len(items) != len(rows):
            raise ValueError(f"unexpected preprocessing changes in {split}: {skipped}")
        records = training.calibration_records(
            model, tokenizer, items, device, 512, cfg["head_max_len"], batch_size=1,
            parallel=training.uses_parallel_layout(cfg),
        )
        split_metrics = {}
        for mode in ("raw", "calibrated"):
            predictions, ces = [], []
            for source, (qtype, logits, target, count) in zip(rows, records, strict=True):
                if count != 2 or not isinstance(source["expected"]["ai_slop"], bool):
                    raise ValueError("this diagnostic requires one Boolean Noul per row")
                gold = int(source["expected"]["ai_slop"])
                np.testing.assert_array_equal(target, [1-gold, gold])
                bucket = training.temp_bucket(qtype, count)
                temperature = (1.0 if mode == "raw" else cfg.get("temperature_by_options", {}).get(
                    bucket, cfg.get("temperature", [1.0, 1.0, 1.0])[qtype]))
                scaled = np.asarray(logits, dtype=np.float64) / temperature
                log_probs = scaled - np.logaddexp.reduce(scaled)
                probs = np.exp(log_probs).tolist()
                if not np.isfinite(scaled).all() or not all(math.isfinite(value) for value in probs):
                    raise ValueError("non-finite evaluation logits or probabilities")
                pred = int(np.argmax(probs))
                predictions.append({"reply_id": source["meta"]["reply_id"],
                    "post_id": source["meta"]["post_id"], "gold": gold, "pred": pred,
                    "conf": probs[pred], "probs": probs, "temperature": temperature,
                    "raw_logits": np.asarray(logits).tolist()})
                ces.append(float(-log_probs[gold]))
            (out/f"{split}_{mode}.jsonl").write_text("".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n" for row in predictions))
            split_metrics[mode] = summarize(predictions, 0.65)
            split_metrics[mode]["cross_entropy"] = float(np.mean(ces))
            split_metrics[mode]["positives"] = sum(row["gold"] for row in predictions)
        raw_outcomes[split] = split_metrics
        print(f"DIAGNOSED {split}: {len(rows)} rows", flush=True)
    write_json(out/"split_metrics.json", raw_outcomes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--loss", required=True, choices=["soft-ce", "rlcd"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a fresh output directory")
    args.out.mkdir(parents=True)
    train_path = ROOT/"data/ai_slop/fold-1/laya_train.jsonl"
    eval_path = ROOT/"data/ai_slop/fold-1/laya_val.jsonl"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    config = training.TrainConfig(loss=args.loss, epochs=8, micro_batch=1, grad_accum=16,
        max_len=512, seed=201, eval_data=str(eval_path), min_abstain_n=5, log_every=10)
    config.validate()
    original_ce, original_rlcd = training.soft_ce_loss, training.rlcd_loss
    actual_updates = 0
    loss_steps = 0
    last_ce = 0.0
    losses = (args.out/"loss_components.jsonl").open("w")
    updates = (args.out/"optimizer_steps.jsonl").open("w")

    def capture_ce(*values, **keywords):
        nonlocal last_ce
        loss = original_ce(*values, **keywords)
        last_ce = float(loss.detach())
        return loss

    def capture_loss(*values, **keywords):
        nonlocal loss_steps
        loss = (original_rlcd(*values, **keywords) if args.loss == "rlcd"
                else capture_ce(*values, **keywords))
        loss_steps += 1
        total = float(loss.detach())
        losses.write(json.dumps({"micro_step": loss_steps, "total": total,
            "ce": last_ce, "policy": total-last_ce, "seconds": time.monotonic()-started})+"\n")
        losses.flush()
        return loss

    def capture_update(optimizer, _values, _keywords):
        nonlocal actual_updates
        if not isinstance(optimizer, torch.optim.AdamW):
            return
        actual_updates += 1
        updates.write(json.dumps({"update": actual_updates,
            "optimizer_type": type(optimizer).__name__,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "seconds": time.monotonic()-started})+"\n")
        updates.flush()

    training.soft_ce_loss = capture_ce if args.loss == "rlcd" else capture_loss
    if args.loss == "rlcd":
        training.rlcd_loss = capture_loss
    hook = optimizer_hooks.register_optimizer_step_post_hook(capture_update)
    try:
        training.finetune(str(train_path), str(args.base), str(args.out/"checkpoint"),
                          config=config, device="cuda")
    finally:
        hook.remove()
        training.soft_ce_loss, training.rlcd_loss = original_ce, original_rlcd
        losses.close()
        updates.close()
        write_json(args.out/"training_observations.json", {"actual_optimizer_steps": actual_updates,
            "planned_optimizer_steps": 88, "micro_steps": loss_steps,
            "seconds": time.monotonic()-started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)})
    torch.cuda.empty_cache()
    diagnose(args.out/"checkpoint", train_path, eval_path, args.out, device)
    paths = [Path(__file__), ROOT/"eval/decision_metrics.py", ROOT/"uv.lock", train_path, eval_path,
             args.base/"model.safetensors", args.out/"checkpoint/model.safetensors"]
    write_json(args.out/"provenance.json", {
        "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(path): file_hash(path) for path in paths},
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(device),
        "packages": {name: importlib.metadata.version(name) for name in ["laya", "torch", "transformers"]},
        "config": vars(config), "total_seconds": time.monotonic()-started,
    })
    print("COMPLETE", args.loss, actual_updates, "actual optimizer steps", flush=True)


if __name__ == "__main__":
    main()
