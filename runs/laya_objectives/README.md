# Paired Laya objective runs, fold 1

Two runs from `ai_slop/compare_laya.py`, identical except `--loss`: `soft-ce`
and `rlcd`. Both start from `convaiinnovations/laya-multilingual` revision
`2ff4decc16921d75e8c311e69d088c68a660a17e`, 8 epochs, seed 201, full-parameter
tuning on one local RTX 3060 Laptop 6 GB. Protocol and interpretation live in
`ai_slop/OBJECTIVE_COMPARISON.md`; this folder holds the artefacts.

## Layout

Each run directory contains the checkpoint, per-split predictions with and
without the fitted temperature, `split_metrics.json`, per-micro-batch loss
components, recorded AdamW updates, `training_observations.json` and
`provenance.json` with source hashes.

## Headline, 48 held-out rows

| Loss | Alerts @0.65 | TP/FP/FN | F1 | AP | Brier (fitted) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `soft-ce` | 18 | 8/10/4 | 0.533 | 0.548 | 0.185 |
| `rlcd` | 29 | 10/19/2 | 0.488 | 0.349 | 0.328 |

Zero-shot on the same rows is 47 alerts, F1 0.373, AP 0.188, Brier 0.751.

## Update counts

The loop plans 88 optimizer updates; the runs recorded 85 (`soft-ce`) and 79
(`rlcd`). The `soft-ce` run's `training_observations.json` says 86 because its
older hook also counted the LBFGS temperature fit;
`optimizer_observations_corrected.json` isolates the 85 AdamW updates. The
difference comes from AMP skipping windows whose scaled
gradients were non-finite, not from a different loop: a one-epoch RLCD probe
(`ai_slop/probe_amp_updates.py`) skipped 6 of its 11 windows, the first five
consecutively, while the loss scale fell from 65536 to 2048. RLCD still reached
0.988 training accuracy, so the held-out gap is not under-training.

## Recompute

```bash
.venv/bin/python ai_slop/compare_laya.py --base "$LAYA_BASE" --loss soft-ce \
  --out runs/laya_objectives/soft-ce-2
.venv/bin/python ai_slop/compare_laya.py --base "$LAYA_BASE" --loss rlcd \
  --out runs/laya_objectives/rlcd-2
.venv/bin/python ai_slop/probe_amp_updates.py --base "$LAYA_BASE" --loss rlcd \
  --epochs 1 --out /tmp/probe-rlcd
```
