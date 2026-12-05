# AI Slop Decision-Model Experiment

## Status and level

This is a **local quick verification**, not a full reproduction and not a
benchmark. It rebuilds the frozen AI/human fixture, trains the two implemented
routes, and checks that the reported predictions, action-threshold metrics and
calibration metrics can be regenerated.

The experiment is deliberately narrower than `x-ai-detect`:

- The upstream human labels are binary `human_is_ai` labels. They are used as a
  proxy for the `ai_slop` Noul. The three-way `category` values in the snapshot
  are provider outputs and are not used as labels.
- The frozen regression export has no `has_media` and no thread input. The
  experiment uses one reply plus its post and author metadata.
- The 239 retained rows have already participated in prompt and threshold
  iteration upstream. The folds are a retrospective check, not a clean
  generalization estimate.

## Pinned inputs

- Code and data source: `x-ai-detect` at
  `69800df39faefcc3e70222905f71cdf1c02d8420`.
- Verdict: `LEC-AI/verdict` at
  `eaaba56bf0bf47ac14d39bc4bca4e73f4ce970d3`, from
  `verdict_mq/setup.sh`.
- Laya: PyPI `laya==0.5.6`, locked in `uv.lock`.
- Model checkpoints: `answerdotai/ModernBERT-base` at
  `8949b909ec900327062f0ebf497f51aef5e6f0c8` for Verdict-MQ and
  `convaiinnovations/laya-multilingual` at
  `2ff4decc16921d75e8c311e69d088c68a660a17e` for Laya.

`ai_slop/prepare.py` reads the three upstream files through `git show HEAD`;
the manifest records the commit, path, split rule and SHA-256 of each input. It
also asserts the expected 239 rows, 62 positives, 23 posts and 209 authors.

## Data and split

After joining kept labels to regression rows:

| item | value |
|---|---:|
| rows | 239 |
| AI proxy labels | 62 |
| human labels | 177 |
| posts | 23 |
| authors | 209 |
| target account | 1 (`9hills`) |
| reply date range | 2026-11-14 to 2026-11-19 (about 4.5 days) |

The split is grouped by `post_url` with seed `20261201`. Five folds contain
48, 50, 47, 46 and 48 validation rows, with 12, 12, 12, 15 and 11 positives.
This prevents replies to the same post from crossing folds, but it does not
remove authors who replied to more than one post. Each validation fold still
contains 7 to 11 rows from authors also present in its training folds.

## Environment

- Python 3.12.12 in the `uv`-managed `.venv` used by the commands below
- PyTorch 2.6.0+cu124
- Transformers 5.24.1
- Datasets 5.2.0
- Laya 0.5.6
- NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB

The Verdict runs use `--bf16`, `--max-len 512` and gradient checkpointing.
Laya uses full-parameter RLCD training, micro-batch 2, gradient accumulation 8,
8 epochs and `--max-len 512`.

The split seed is `20261201`. The five Verdict folds use seeds 101–105; the
Laya run uses seed 201. The exploratory runs were executed with Python 3.13.9;
the `.venv` created from the lock file uses 3.12.12 with the same pinned
package versions.

## Commands

From the experiment repository:

```bash
uv sync --frozen
bash verdict_mq/setup.sh

PY=.venv/bin/python
XAI=/path/to/x-ai-detect
export HF_HUB_OFFLINE=0

$PY ai_slop/prepare.py --source "$XAI" --out data/ai_slop
FOLDS="1 2 3 4 5" PYTHON="$PY" bash ai_slop/run_verdict.sh
$PY ai_slop/collect.py \
  --route verdict \
  --out runs/ai_slop_verdict_oof/preds.jsonl
$PY eval/decision_metrics.py \
  --preds runs/ai_slop_verdict_oof/preds.jsonl \
  --out runs/ai_slop_verdict_oof/metrics.json \
  --markdown runs/ai_slop_verdict_oof/metrics.md \
  --threshold 0.65 \
  --title "Verdict-MQ ai_slop five-fold OOF"

FOLD=1 PYTHON="$PY" bash ai_slop/run_laya_zeroshot.sh
FOLDS=1 PYTHON="$PY" bash ai_slop/run_laya.sh
```

### Paired objective comparison, fold 1

`ai_slop/compare_laya.py` replaces the single-objective loop for the
cross-entropy versus RLCD comparison. Both runs use 8 epochs, seed 201,
micro-batch 1, accumulation 16, max length 512, and differ only in `--loss`:

```bash
BASE=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download(repo_id="convaiinnovations/laya-multilingual", revision="2ff4decc16921d75e8c311e69d088c68a660a17e"))')
.venv/bin/python ai_slop/compare_laya.py --base "$BASE" --loss soft-ce \
  --out runs/laya_objectives/soft-ce
.venv/bin/python ai_slop/compare_laya.py --base "$BASE" --loss rlcd \
  --out runs/laya_objectives/rlcd
```

Protocol, results and limits are in `ai_slop/OBJECTIVE_COMPARISON.md`; the
saved artefacts are described in `runs/laya_objectives/README.md`. The run
needs an empty output directory and a CUDA device with roughly 6 GB.

The current packaged action threshold is 0.65. The frozen regression file's
header records 0.64; this experiment evaluates against the current plugin
threshold and does not tune either value on a validation fold.

The zero-shot script writes prediction and metric files directly. The Laya
trainer's `train_report.json` is copied from the checkpoint directory to the
run directory; its `before` block is the zero-shot evaluation and its `after`
block is the post-training evaluation.

Training seeds are fixed by fold: Verdict-MQ uses `100 + fold` and Laya uses
`200 + fold`; the data split seed is `20261201`.

## Successful outputs

The quick-verification signal is:

- `data/ai_slop/manifest.json` exists and records 239 rows and five folds.
- `runs/ai_slop_verdict_oof/preds.jsonl` has 239 unique `reply_id` values.
- The five Verdict fold directories each contain `metrics.json`,
  `metrics.md` and `preds.jsonl`.
- The Laya fold directory contains predictions, metrics and a
  `train_report.json`.
- New Laya runs also contain `run.log`, `hardware.txt` and `run_manifest.json`;
  these are observability artifacts, not additional model inputs.
- Every prediction row has `reply_id`, `post_id`, `fold`, `gold`, `pred`,
  `conf` and a two-element `probs` array.

## Reported results

The original local results below are preserved. A fresh Runpod execution of the
real AI reply case, including the locked environment, 1-epoch smoke, 8-epoch run,
timings, GPU samples, raw logs and corrected evaluation, is documented in
[runs/runpod-ai-slop/README.md](runs/runpod-ai-slop/README.md).

Verdict-MQ five-fold OOF at the fixed 0.65 threshold:

| metric | value |
|---|---:|
| alerts | 25 |
| precision | 0.880 |
| recall | 0.355 |
| F1 | 0.506 |
| average precision | 0.691 |
| ROC-AUC | 0.803 |
| Brier | 0.138 |
| ECE | 0.088 |

The all-human no-skill baseline has accuracy 0.741, AP 0.259 and Brier 0.259.
The per-fold F1 values are undefined, 0.588, 0.286, 0.839 and 0.308; fold 1
has no alerts. A post-cluster bootstrap gives 95% intervals of [0.158, 0.697]
for F1, [0.458, 0.825] for AP, [0.678, 0.871] for ROC-AUC and [0.100, 0.186]
for Brier. The F1 interval excludes resamples where F1 is undefined because a
cluster bootstrap sample contains no alerts; it does not represent the
zero-alert risk.

Laya multilingual, fold 1 only:

| run | alerts | precision | recall | F1 | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| zero-shot | 47 | 0.234 | 0.917 | 0.373 | 0.188 | 0.751 |
| 8-epoch RLCD | 14 | 0.143 | 0.167 | 0.154 | 0.236 | 0.352 |

The Laya trainer fitted the Noul temperature on 19 calibration items and hit
the 5.0 upper clamp. That is too small and too boundary-constrained to support a
post-hoc calibration claim.

The `brier_top1` field in Laya's `train_report.json` is a top-1 confidence
metric. The article's Brier number comes from `eval/decision_metrics.py` and
uses the probability assigned to the positive class, so these two fields are
not interchangeable. The saved fold-1 run predates the logging wrapper below:
it has the checkpoint, predictions, metrics and train report, but no raw
stdout/stderr or hardware snapshot. A new run is the observable path; it saves
those files alongside the result.

## Artifacts

```text
data/ai_slop/manifest.json
data/ai_slop/fold-{1..5}/ai_slop_{train,val}.jsonl
data/ai_slop/fold-{1..5}/laya_{train,val}.jsonl
runs/ai_slop_verdict_fold{1..5}/{preds.jsonl,metrics.json,metrics.md}
runs/ai_slop_verdict_oof/{preds.jsonl,metrics.json,metrics.md}
runs/ai_slop_laya_fold1/{preds.jsonl,metrics.json,metrics.md}
runs/ai_slop_laya_fold1/train_report.json
runs/ai_slop_laya_zeroshot_fold1/{preds.jsonl,metrics.json,metrics.md}
```

Checkpoints are not part of the reported result. The raw source checkout is
outside this repository; the manifest hashes identify the exact inputs.

## Limits

- The task is a compact binary proxy, not the full prompt, thread mode or
  three-way category task in `x-ai-detect`.
- The post-level split leaves author overlap. It cannot support an
  author-level or cross-account generalization claim.
- The labels are retrospective and were already used during prompt/threshold
  iteration.
- The data covers one account, about 4.5 days and text-only inputs.
- Laya is a single-fold route check. Its result is not comparable to the
  five-fold Verdict OOF result.
- No latency, throughput, memory or cost benchmark was collected.

## Protocol audit and Runpod smoke path

Before training, run the token-budget and split audit against the fixed base
checkpoint:

```bash
PY=.venv/bin/python
$PY ai_slop/audit_laya.py \
  --base "$LAYA_BASE" \
  --out runs/laya_protocol_audit.json
```

The fold-1 audit used for this article reports no reply or post overlap between
training and final evaluation. Nine author handles occur on both sides, so the
result is a post-held-out, not an author-held-out, estimate. The 19-row
calibration slice shares nine posts with the 172-row gradient-training slice;
that is expected for the current protocol because calibration is a post-mixed
subset of the 191 training rows. All 48 final evaluation states fit within the
512-token budget used by the fine-tuning and prediction scripts; the original
base checkpoint advertises a 1024-token budget, so the scripts now force 512 for
both paths.

A disposable Runpod training check uses a GPU Pod and a network volume. The
current scripts refuse to overwrite an existing run directory and cache the
fixed base checkpoint under `HF_HOME` on the volume:

```bash
export HF_HOME=/workspace/hf-cache
export RUN_ROOT=/workspace/runs/run-$(date +%Y%m%d-%H%M%S)
export LAYA_REVISION=2ff4decc16921d75e8c311e69d088c68a660a17e
uv sync --frozen
PY=.venv/bin/python
$PY ai_slop/prepare.py --source /workspace/x-ai-detect --out data/ai_slop
FOLD=1 RUN_ROOT="$RUN_ROOT" PYTHON="$PY" bash ai_slop/run_laya_zeroshot.sh
FOLDS=1 RUN_ROOT="$RUN_ROOT" PYTHON="$PY" EPOCHS=1 bash ai_slop/run_laya.sh
```

The one-epoch command is a path smoke, not the article result. Success means
that the base model loads, CUDA is visible, the trainer writes a checkpoint,
and the prediction and metrics files contain 48 rows. Each new run also saves
`run.log`, `hardware.txt`, `epoch_loss.json` and `run_manifest.json`; the log contains the per-step
and per-epoch losses emitted by Laya, while the manifest records package
versions, GPU driver, input hashes, environment overrides and output hashes.
The article's reported
8-epoch numbers require the same command with `EPOCHS=8` and a fresh run root.
Keep the checkpoint and logs on the network volume; remove the Pod after the
run to stop GPU billing. The experiment does not expose a service port.
