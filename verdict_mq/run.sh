#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY=python3
fi
MODE="${1:-soft}"
if [[ "$MODE" != "soft" && "$MODE" != "hard" ]]; then
  echo "usage: $0 [soft|hard]" >&2
  exit 2
fi

"$PY" "$ROOT/data/make_tickets.py" --out "$ROOT/data/generated"
bash "$ROOT/verdict_mq/setup.sh"

DATA_DIR="$ROOT/data/generated/verdict_${MODE}"
OUT="$ROOT/runs/verdict_${MODE}"
mkdir -p "$OUT"

args=(
  --tasks "ticket_demo@$DATA_DIR"
  --out "$OUT/checkpoint"
  --init answerdotai/ModernBERT-base
  --epochs "${EPOCHS:-3}"
  --batch-cases "${BATCH_CASES:-4}"
  --lr 2e-5
  --warmup-frac 0.2
  --marker cls
  --bf16
  --max-len 1024
  --option-dropout 0.3
)
if [[ "$MODE" == "soft" ]]; then
  args+=(--soft)
fi
if [[ "${GRAD_CKPT:-0}" == "1" ]]; then
  args+=(--grad-ckpt)
fi

"$PY" "$ROOT/vendor/verdict/scripts/train_mq.py" "${args[@]}"
"$PY" "$ROOT/verdict_mq/predict.py" \
  --verdict-repo "$ROOT/vendor/verdict" \
  --data-dir "$DATA_DIR" \
  --ckpt "$OUT/checkpoint" \
  --out "$OUT/preds.jsonl"
"$PY" "$ROOT/eval/evaluate.py" \
  --preds "$OUT/preds.jsonl" \
  --out "$OUT/metrics.json" \
  --markdown "$OUT/metrics.md"
