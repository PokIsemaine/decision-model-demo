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
