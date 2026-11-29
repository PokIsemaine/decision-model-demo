#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY=python3
fi
VERDICT_REPO="${VERDICT_REPO:-$ROOT/vendor/verdict}"
VERDICT_COMMIT="${VERDICT_COMMIT:-eaaba56bf0bf47ac14d39bc4bca4e73f4ce970d3}"

if [[ ! -d "$VERDICT_REPO/.git" ]]; then
  mkdir -p "$(dirname "$VERDICT_REPO")"
  git clone https://github.com/LEC-AI/verdict.git "$VERDICT_REPO"
fi

git -C "$VERDICT_REPO" fetch --quiet origin
git -C "$VERDICT_REPO" checkout --quiet "$VERDICT_COMMIT"
uv pip install --python "$PY" -q --no-deps -e "$VERDICT_REPO"
