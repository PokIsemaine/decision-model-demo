#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
FOLDS="${FOLDS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export PYTHONUNBUFFERED=1
BASE="$("$PY" "$ROOT/ai_slop/resolve_laya.py")"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs}"

for fold in $FOLDS; do
  data_dir="$ROOT/data/ai_slop/fold-$fold"
  out="$RUN_ROOT/ai_slop_laya_fold$fold"
  if [[ -e "$out/checkpoint" || -e "$out/preds.jsonl" ]]; then
    echo "Refusing to overwrite $out; set RUN_ROOT to a fresh directory." >&2
    exit 1
  fi
  mkdir -p "$out"
  run_logged() { "$@" 2>&1 | tee -a "$out/run.log"; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/hardware.txt" || true
  run_logged "$PY" -m laya.train_cli \
    --data "$data_dir/laya_train.jsonl" \
    --eval-data "$data_dir/laya_val.jsonl" \
    --base "$BASE" \
    --out "$out/checkpoint" \
    --loss "${LOSS:-rlcd}" \
    --epochs "${EPOCHS:-8}" \
    --micro-batch "${MICRO_BATCH:-2}" \
    --grad-accum "${GRAD_ACCUM:-8}" \
    --max-len "${MAX_LEN:-512}" \
    --target-error 0.10 \
    --min-abstain-n 5 \
    --device auto \
    --seed "$((200 + fold))"
  "$PY" "$ROOT/ai_slop/extract_epoch_loss.py" "$out/run.log" "$out/epoch_loss.json"
  cp "$out/checkpoint/train_report.json" "$out/train_report.json"
  run_logged "$PY" "$ROOT/laya/predict.py" \
    --ckpt "$out/checkpoint" \
    --data "$data_dir/laya_val.jsonl" \
    --max-len "${MAX_LEN:-512}" \
    --out "$out/preds.jsonl"
  run_logged "$PY" "$ROOT/eval/decision_metrics.py" \
    --preds "$out/preds.jsonl" \
    --out "$out/metrics.json" \
    --threshold 0.65 \
    --markdown "$out/metrics.md" \
    --title "Laya multilingual RLCD ai_slop fold $fold" \
    >/dev/null
  "$PY" "$ROOT/ai_slop/record_run.py" \
    --out "$out" --base "$BASE" \
    --train-data "$data_dir/laya_train.jsonl" \
    --eval-data "$data_dir/laya_val.jsonl" >/dev/null
done
