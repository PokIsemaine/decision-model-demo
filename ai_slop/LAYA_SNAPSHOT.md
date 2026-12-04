# Laya AI Slop snapshot

This archive contains the fold-1 inputs, exact scripts, environment lock and saved
predictions for the article's Laya before/after comparison. `SNAPSHOT.json` lists
the SHA-256 of each included file and the original local checkpoint, when present.
The archive filename contains the archive's own SHA-256.

The archive is a local result package. The same inputs, scripts and saved
predictions are also available in this Git repository; use a full commit SHA
when citing them. The archive excludes model weights, credentials, environments,
and Verdict code and results. The general `REPRODUCE_AI_SLOP.md` also describes
earlier Verdict runs; only its Laya sections apply to this package.

The packaged fold-1 run predates the logging wrapper: it contains the saved
predictions, metrics, checkpoint metadata and train report, but not raw training
stdout/stderr or a GPU snapshot. Re-running with the current script adds
`run.log`, `hardware.txt`, `epoch_loss.json` and `run_manifest.json`.

## Verify and recalculate metrics

After checking the adjacent `.sha256` file, extract into an empty directory. Check
each extracted file against the digest in `SNAPSHOT.json`. Recalculate the saved
48-row predictions with Python 3.12; this does not require a GPU or model download:

```bash
python3 eval/decision_metrics.py \
  --preds runs/ai_slop_laya_zeroshot_fold1/preds.jsonl \
  --out /tmp/laya-before-metrics.json --threshold 0.65
python3 eval/decision_metrics.py \
  --preds runs/ai_slop_laya_fold1/preds.jsonl \
  --out /tmp/laya-after-metrics.json --threshold 0.65
```

Expected point estimates:

| Run | TP | FP | FN | AP | Binary Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 11 | 36 | 1 | 0.187608 | 0.751246 |
| Fine-tuning + temperature scaling | 2 | 12 | 10 | 0.236322 | 0.351801 |

## Train again

The prepared training file contains 191 rows. Laya holds out 19 internally for
temperature fitting and uses 172 for gradient updates. The separate validation
file contains the 48 final evaluation rows. The source manifest records the
upstream input hashes and post-level split.

`runs/laya_protocol_audit.json` records the protocol audit: no reply or post
overlap between training and final evaluation, nine author handles shared
across those sides, nine posts shared by the gradient and calibration slices,
and no validation-row truncation at the 512-token budget used by both training
and prediction. The base checkpoint advertises a 1024-token budget; the
experiment scripts override it to 512 for a comparable before/after path.

Install the locked environment, download the fixed base-model revision, then run
the bundled scripts with that local snapshot as their base:

```bash
uv sync --frozen
LAYA_BASE=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download(repo_id="convaiinnovations/laya-multilingual", revision="2ff4decc16921d75e8c311e69d088c68a660a17e"))')
export LAYA_BASE
RUN_ROOT=/workspace/runs/fresh-run \
FOLD=1 PYTHON=.venv/bin/python bash ai_slop/run_laya_zeroshot.sh
FOLDS=1 RUN_ROOT=/workspace/runs/fresh-run PYTHON=.venv/bin/python \
  bash ai_slop/run_laya.sh
```

Training requires a compatible CUDA environment and model download access. The
recorded run used a 6 GB RTX 3060 Laptop GPU. The scripts refuse to overwrite
existing predictions or checkpoints, so set `RUN_ROOT` to a fresh directory.
Only metric recalculation from the archive has been verified during packaging;
training has not been rerun from a clean environment, and exact floating-point
agreement across GPUs or Python versions is not promised. Runtime, power and
cloud cost were not measured. The checkpoint hash identifies the original local
weights but does not make those weights available inside the archive.

To create a new snapshot from the full original experiment checkout, run
`python3 ai_slop/package_laya.py`. All file hashes, including changed scripts, are
recalculated. Do not replace an old package under its old hash.
