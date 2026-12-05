#!/usr/bin/env python3
"""Count optimizer updates that AMP skipped, and the loss-scale trajectory.

A full run reports only the update windows that reached `optimizer.step()`. This probe
records every window instead, so a shortfall between planned and actual updates can be
attributed to skipped updates or to a change in the loop.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.amp

import laya.train as training

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--loss", required=True, choices=["soft-ce", "rlcd"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        if not args.out.name.startswith("probe-"):
            raise ValueError("refusing to overwrite a non-probe output directory")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    original = torch.amp.GradScaler._maybe_opt_step
    events: list[dict] = []

    def hooked(self, optimizer, optimizer_state, *values, **keywords):
        found_inf = sum(int(v.item()) for v in optimizer_state["found_inf_per_device"].values())
        scale_before = float(self.get_scale())
        result = original(self, optimizer, optimizer_state, *values, **keywords)
        events.append({"found_inf": found_inf, "skipped": found_inf > 0,
                       "scale_before": scale_before})
        return result

    torch.amp.GradScaler._maybe_opt_step = hooked
    config = training.TrainConfig(
        loss=args.loss, epochs=args.epochs, micro_batch=1, grad_accum=16, max_len=512,
        seed=201, eval_data=str(ROOT / "data/ai_slop/fold-1/laya_val.jsonl"),
        min_abstain_n=5, log_every=0)
    try:
        training.finetune(str(ROOT / "data/ai_slop/fold-1/laya_train.jsonl"), str(args.base),
                          str(args.out / "checkpoint"), config=config, device="cuda")
    finally:
        torch.amp.GradScaler._maybe_opt_step = original

    payload = {
        "loss": args.loss,
        "epochs": args.epochs,
        "windows": len(events),
        "skipped": sum(event["skipped"] for event in events),
        "skipped_windows": [index for index, event in enumerate(events) if event["skipped"]],
        "scales": [event["scale_before"] for event in events],
        "events": events,
    }
    (args.out / "amp_updates.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in
                      ("windows", "skipped", "skipped_windows", "scales")}, indent=2))


if __name__ == "__main__":
    main()
