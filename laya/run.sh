#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY=python3
fi
uv pip install --python "$PY" -q -r "$ROOT/requirements-laya.txt"
"$PY" "$ROOT/data/make_tickets.py" --out "$ROOT/data/generated"

OUT="$ROOT/runs/laya_rlcd"
mkdir -p "$OUT"

"$PY" -m laya.train_cli \
  --data "$ROOT/data/generated/laya_train_soft.jsonl" \
  --base convaiinnovations/laya \
  --out "$OUT/checkpoint" \
  --loss rlcd \
  --epochs "${EPOCHS:-8}" \
  --micro-batch "${MICRO_BATCH:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --shuffle-options \
  --eval-data "$ROOT/data/generated/laya_val.jsonl" \
  --target-error 0.10 \
  --device auto \
  --seed 0

"$PY" "$ROOT/laya/predict.py" \
  --ckpt "$OUT/checkpoint" \
  --data "$ROOT/data/generated/laya_val.jsonl" \
  --out "$OUT/preds.jsonl"
"$PY" "$ROOT/eval/evaluate.py" \
  --preds "$OUT/preds.jsonl" \
  --out "$OUT/metrics.json" \
  --markdown "$OUT/metrics.md"
