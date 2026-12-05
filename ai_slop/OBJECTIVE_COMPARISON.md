# Laya loss diagnostic protocol

Question: does plain cross-entropy fit this fixture better than RLCD plus
cross-entropy, and where does performance separate between training and new rows?

Both runs start from `convaiinnovations/laya-multilingual` revision
`2ff4decc16921d75e8c311e69d088c68a660a17e`, with Laya 0.5.6 and the locked
environment. They run sequentially on the same local RTX 3060 Laptop GPU.
The only training-configuration difference is `loss=soft-ce` versus `loss=rlcd`.
With Boolean one-hot targets and zero label smoothing, `soft-ce` is ordinary
hard-label cross-entropy.

- Fold 1, fixed files: 191 training-file rows, 48 final evaluation rows.
- Laya's fixed calibration split: 172 gradient rows (46 AI), 19 calibration
  rows (4 AI), seed 20260922. Calibration rows never receive gradient updates.
- Both runs: 8 epochs, seed 201, full-parameter tuning, encoder learning rate
  2.5e-5, head learning rate 1e-4, max length 512, micro-batch 1, accumulation 16.
  Effective batch is up to 16; planned optimizer updates are 88.
- The micro-batch differs from the earlier cloud run to fit local memory, so
  this experiment includes a fresh RLCD run on the same hardware as CE.
- Save training, calibration and final-evaluation predictions with temperature
  1 and with the checkpoint's fitted temperature. Derive both from identical
  unrounded logits; do not run inference twice or invert rounded probabilities.
- Report accuracy at 0.5, action metrics at the fixed 0.65 threshold, AP, Brier
  and predictive cross-entropy. Raw logits, targets, IDs and temperatures are saved.
- Record CE and policy loss separately, actual optimizer step calls, learning
  rates, epoch losses, runtime, peak allocated/reserved CUDA memory and source hashes.
- Freeze budgets and thresholds before running. No best-epoch selection, tuning
  or repeated seed search using the 48 final-evaluation rows.

## Results

One seed, fold 1, the same 48 held-out rows for every column. `T=1` is the
checkpoint's raw output; `fitted` applies the checkpoint's temperature map.

| Run | Updates | Train acc | Train Brier | Calib Brier (T=1 → fitted) | Alerts | TP/FP/FN | F1 | AP | Brier (T=1 → fitted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | – | – | – | – | 47 | 11/36/1 | 0.373 | 0.188 | 0.751 |
| Cross-entropy | 85/88 | 1.000 | <0.001 | 0.163 → 0.119 | 18 | 8/10/4 | 0.533 | 0.548 | 0.277 → 0.185 |
| RLCD | 79/88 | 0.988 | 0.012 | 0.158 → 0.123 | 29 | 10/19/2 | 0.488 | 0.349 | 0.436 → 0.328 |

Alerts, F1 and AP use the fitted temperature for the two trained runs. Calibration
rows are the 19 rows Laya holds out of the 191 training-file rows; they receive no
gradient updates but share posts with the gradient rows.

Both training objectives move the action and the ranking away from the
zero-shot model, which alerts on 47 of 48 rows. Neither is a clean win. On this
split, cross-entropy is ahead on every reported metric, and it is the only run
that beats both no-skill references: always reporting 0 gives Brier 0.25, and a
constant score gives AP 0.25. RLCD's fitted Brier of 0.328 is worse than always
reporting 0, so its probabilities are less usable than a constant, even though
its AP of 0.349 shows it does rank AI replies above chance.

RLCD's fit is concentrated on the gradient rows: near-perfect training scores,
held-out probabilities worse than a constant. The reward term did not buy
probability quality on unseen rows here.

## Actual versus planned updates

The loop plans 88 optimizer updates and both runs fall short: 85 for
cross-entropy and 79 for RLCD. (The cross-entropy run predates the hook filter:
its `training_observations.json` reports 86 because it also counted the LBFGS
temperature fit; `optimizer_observations_corrected.json` isolates the 85 AdamW
updates.) `ai_slop/probe_amp_updates.py` records every
accumulation window instead of only the applied updates. In a one-epoch RLCD
probe, the first five windows at the start of training carried non-finite
scaled gradients; AMP skipped them and halved the loss scale from 65536 to
2048, after which updates resumed (6 of the probe's 11 windows were skipped in
total). This is consistent with the RLCD term: the
Gaussian log-density is divided by `2 * sigma ** 2`, and sigma anneals to 0.1,
so its gradient magnitude grows by about 100x relative to the reported logits.
The shortfall therefore is an AMP overflow effect, not a change in the loop, and
it means "8 epochs" is not exactly the same number of weight updates under the
two objectives. RLCD still reached 0.988 training accuracy, so the gap on the
held-out rows is not an under-training artifact.

The Laya 0.5.6 package documents the same direction independently:
`loss="soft-ce"` exists because upstream issue #741 measured no gain from the
extra term on the typed-decisions split.

Training-row performance diagnoses fitting. Calibration-row performance before
temperature fitting diagnoses behavior on rows without gradient updates; its
post-temperature metrics measure calibration fit, not independent validation.
Posts overlap between gradient and calibration rows. The final 48 rows hold out
posts but can share authors, and were already inspected during earlier work.
All interpretations are retrospective and descriptive. One seed does not establish
that either training objective is generally superior; stochastic gradient noise
also differs between objectives.

Example commands from the repository root:

```bash
BASE=/path/to/the/fixed/laya-multilingual/snapshot
.venv/bin/python ai_slop/compare_laya.py --base "$BASE" --loss soft-ce \
  --out runs/laya_objectives/soft-ce
.venv/bin/python ai_slop/compare_laya.py --base "$BASE" --loss rlcd \
  --out runs/laya_objectives/rlcd
```
