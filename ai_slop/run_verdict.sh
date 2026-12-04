#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
FOLDS="${FOLDS:-1 2 3 4 5}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

for fold in $FOLDS; do
  data_dir="$ROOT/data/ai_slop/fold-$fold"
  out="$ROOT/runs/ai_slop_verdict_fold$fold"
  mkdir -p "$out"
  "$PY" "$ROOT/vendor/verdict/scripts/train_mq.py" \
    --tasks "ai_slop@$data_dir" \
    --out "$out/checkpoint" \
    --init answerdotai/ModernBERT-base \
    --epochs "${EPOCHS:-3}" \
    --batch-cases "${BATCH_CASES:-4}" \
    --lr 2e-5 \
    --warmup-frac 0.2 \
    --marker cls \
    --bf16 \
    --max-len 512 \
    --seed "$((100 + fold))" \
    --grad-ckpt
  "$PY" "$ROOT/verdict_mq/predict.py" \
    --verdict-repo "$ROOT/vendor/verdict" \
    --data-dir "$data_dir" \
    --task ai_slop \
    --ckpt "$out/checkpoint" \
    --out "$out/preds.jsonl"
  "$PY" "$ROOT/eval/decision_metrics.py" \
    --preds "$out/preds.jsonl" \
    --out "$out/metrics.json" \
    --markdown "$out/metrics.md" \
    --title "Verdict-MQ ai_slop fold $fold" \
    >/dev/null
done
