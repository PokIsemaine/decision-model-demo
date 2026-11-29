# Measured Results

Run date: 2026-11-29. Hardware: one NVIDIA RTX 3060 Laptop GPU, 6 GB.
Validation: 100 tickets, 200 decisions. Full environment and commands are in
[REPRODUCE.md](REPRODUCE.md).

| route | training signal | accuracy | ECE | coverage@0.7 | risk@0.7 |
|---|---|---:|---:|---:|---:|
| Verdict-MQ | hard labels | 1.000 | 0.0001 | 1.000 | 0.000 |
| Verdict-MQ | synthetic soft labels | 1.000 | 0.243 | 0.890 | 0.000 |
| Laya | RLCD | 0.995 | 0.250 | 0.980 | 0.000 |

## What the numbers show

This fixture is saturated. All three runs are at or near 100% accuracy, so it
cannot answer which training route is better.

The calibration column is the useful negative example. The hard-label model
pushes almost every prediction to confidence 1.0. Because the validation set
has no errors, its ECE is almost zero. The soft-label model learns the
teacher's maximum probabilities of roughly 0.72-0.90, so on the same all-correct
set it is systematically under-confident and reports an ECE of 0.243. Laya's
RLCD run behaves like the soft-label run on calibration and makes one error.

Reading ECE alone would therefore rank the most overconfident model first. The
ranking only becomes meaningful on a harder evaluation set with realistic
errors and ambiguity, and with a threshold policy chosen for the downstream
cost.

## Per-task slices

| run | task | n | accuracy | ECE | coverage@0.7 | risk@0.7 |
|---|---|---:|---:|---:|---:|---:|
| Verdict-MQ hard | route | 100 | 1.000 | 0.0001 | 1.000 | 0.000 |
| Verdict-MQ hard | safety | 100 | 1.000 | 0.0000 | 1.000 | 0.000 |
| Verdict-MQ soft | route | 100 | 1.000 | 0.258 | 0.850 | 0.000 |
| Verdict-MQ soft | safety | 100 | 1.000 | 0.227 | 0.930 | 0.000 |
| Laya RLCD | route | 100 | 1.000 | 0.252 | 0.980 | 0.000 |
| Laya RLCD | safety | 100 | 0.990 | 0.247 | 0.980 | 0.000 |

Raw rows are in `runs/*/preds.jsonl`; aggregate values are in
`runs/*/metrics.json`.

## What this does not show

- It does not compare the published Verdict-MQ and Laya systems. Verdict-MQ
  here uses `ModernBERT-base`, not the paper's full configuration.
- It does not establish that hard labels calibrate better. The near-zero ECE is
  an artifact of 100% accuracy plus near-1.0 confidence.
- It does not cover Box, images, multilingual inputs or production traffic.
- It does not measure latency, cost or memory.

Use this repository to check that the training and evaluation pipeline runs,
then replace the fixture with a frozen, harder sample from the target
distribution before making a selection decision.
