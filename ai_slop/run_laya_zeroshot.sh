#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
FOLD="${FOLD:-1}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export PYTHONUNBUFFERED=1
BASE="$("$PY" "$ROOT/ai_slop/resolve_laya.py")"
OUT="${RUN_ROOT:-$ROOT/runs}/ai_slop_laya_zeroshot_fold$FOLD"
DATA="$ROOT/data/ai_slop/fold-$FOLD/laya_val.jsonl"

if [[ -e "$OUT/preds.jsonl" ]]; then
  echo "Refusing to overwrite $OUT; set RUN_ROOT to a fresh directory." >&2
  exit 1
fi
mkdir -p "$OUT"
"$PY" "$ROOT/laya/predict.py" \
  --ckpt "$BASE" \
  --data "$DATA" \
  --questions "$ROOT/data/ai_slop/laya_questions.json" \
  --max-len "${MAX_LEN:-512}" \
  --out "$OUT/preds.jsonl"
"$PY" "$ROOT/eval/decision_metrics.py" \
  --preds "$OUT/preds.jsonl" \
  --out "$OUT/metrics.json" \
  --markdown "$OUT/metrics.md" \
  --threshold 0.65 \
  --title "Laya multilingual zero-shot fold $FOLD"
