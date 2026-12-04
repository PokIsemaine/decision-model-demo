# Runpod: real AI reply detection, fold 1

Completed on 2026-12-04 UTC (2026-12-05 Asia/Shanghai). This run uses the
real-data binary proxy from `x-ai-detect`, not the synthetic ticket fixture.

## Fixed configuration

- Training source: commit `ab559854b72cf57a666ca3aed1dac3d5926d8923`.
- Base: `convaiinnovations/laya-multilingual`, revision
  `2ff4decc16921d75e8c311e69d088c68a660a17e`.
- Python 3.12.3; `uv sync --frozen`; Laya 0.5.6, PyTorch 2.6.0+cu124,
  Transformers 5.24.1. Full package versions are in `packages.txt`.
- One RTX 4090 24 GB, driver 595.112.07; Runpod Secure Pod
  `6br9cl7v3920kc`, catalog and Pod rate $0.89/hour.
- 191 training-file rows: 172 for gradient updates and 19 for temperature
  fitting. The final evaluation has 48 replies (12 AI, 36 human), with no
  reply or post overlap with training. Nine author handles overlap.
- Full-parameter RLCD plus cross-entropy, 8 epochs, micro-batch 2,
  gradient accumulation 8, max length 512, seed 201; planned optimizer budget
  88 updates. See `ai_slop_laya_fold1/train_report.json` for all parameters.
- The separate 1-epoch run was a path smoke. The full run started again from
  the fixed base, with the 8-epoch budget fixed beforehand. No checkpoint or
  threshold was selected using final evaluation scores.

## Results from saved final predictions

All action metrics use probability >= 0.65. Both columns use the same 48 reply
IDs and human labels, and the same 512-token limit.

| Metric | Base | 8 epochs plus temperature fitting |
| --- | ---: | ---: |
| Alerts | 47 | 7 |
| Correct AI alerts | 11 | 0 |
| Human false alerts | 36 | 7 |
| Missed AI replies | 1 | 12 |
| Precision | 0.2340 | 0.0000 |
| Recall | 0.9167 | 0.0000 |
| F1 | 0.3729 | 0.0000 |
| AP | 0.187608 | 0.272417 |
| Binary Brier | 0.752138 | 0.290640 |

The pipeline runs, but the fixed-threshold filtering result is worse. Every AI
reply is missed. Brier improves over the base but remains worse than assigning
AI probability zero to all replies (Brier 0.25). AP is slightly above the
all-tied reference of 0.25 on this small sample. The fitted temperature again
reaches its upper limit of 5 with only 19 calibration rows. This is a pipeline
check; it does not establish deployment quality or RLCD's isolated contribution.

The original evaluator returned `null`/`n/a` for F1 when both precision and
recall were zero despite having alerts. This was an evaluator bug: the count
formula gives F1 = 2TP / (2TP + FP + FN) = 0. `evaluation_corrected/` contains
the recalculated baseline, smoke and full metrics using the corrected evaluator.
Original trainer outputs and metrics are preserved in their original directories.
The evaluator still reports F1 as unavailable for zero-alert samples, matching
the pre-existing reporting convention; zero-alert bootstrap samples are omitted
from F1 intervals, so those intervals do not characterize zero-alert risk.

Recalculate the full result without a GPU:

```bash
python3 eval/decision_metrics.py \
  --preds runs/runpod-ai-slop/ai_slop_laya_fold1/preds.jsonl \
  --out /tmp/runpod-full-replay.json --threshold 0.65
```

## Timing, observations and integrity

- Base prediction and metric computation: 32.89 seconds.
- One-epoch training, calibration, prediction, metrics and manifest: 53.76 seconds.
- Eight-epoch training, calibration, prediction, metrics and manifest:
  **125.76 seconds**. This is the entire `run_laya.sh` invocation, including
  checkpoint I/O; it is not isolated GPU compute time.
- The runner took 341 seconds from environment setup to final verification.
  Pod provisioning, downloading results and cleanup are outside that interval.
- `gpu_samples.csv` contains 116 samples at roughly two-second intervals.
  Highest sampled GPU memory was **6,792 MiB**; sampling can miss brief peaks.
- `driver.log`, `stages.log`, per-run `run.log`, `epoch_loss.json`, GNU time
  reports, hardware reports, package versions and run manifests are retained.
- The runner exited 0. All 8 epoch losses were recorded; the 48 reply IDs and
  labels match before and after training. All 170 tensors in the final local
  checkpoint were checked for finite values. No NaN, OOM or scheduler-step
  warning appeared in this run; the deprecation and small-calibration warnings
  remain in the raw logs.
- The downloaded raw archive SHA-256 is
  `9ea5ab390c409657f075405b50606458890b26a35299166fb3eae8f20a6e76ba`.
  Its 40 included files passed `SHA256SUMS`, including the final model weights.
  Checkpoints and the raw 647 MiB archive are retained locally and are not
  committed to Git. `checkpoint_latest` and smoke weights were omitted from
  the download; the final 8-epoch checkpoint was retained.
- The Pod and its disk were deleted only after download and checksum validation.
  No network volume was created in this retry. The billing read had not yet
  returned a record, so this report does not claim a final billed amount.

The published files support metric replay. Reloading or retraining weights
requires CUDA and model download access. `runner.sh` records the actual cloud
entrypoint; it assumes `/workspace/decision-model-demo`, and uses the frozen
environment and a fresh output directory. Exact floating-point agreement across
GPUs is not guaranteed. Old local runs remain under their original paths and
are not overwritten by this cloud retry.

The observations locate failures in setup, training, calibration and evaluation.
They do not record per-step RLCD/CE loss components, gradients or actual AdamW
step counts; 88 is the planned optimizer budget, not an instrumented counter.
