#!/usr/bin/env bash
set -euo pipefail
cd /workspace/decision-model-demo
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export LAYA_REVISION=2ff4decc16921d75e8c311e69d088c68a660a17e
export MAX_LEN=512
export PYTHONUNBUFFERED=1
export PYTHON=/workspace/decision-model-demo/.venv/bin/python
export RUN_ROOT=/workspace/decision-model-demo/runs/runpod-ai-slop
mkdir -p "$RUN_ROOT"
stage() { date -u +'%Y-%m-%dT%H:%M:%SZ' | xargs echo "$1" | tee -a "$RUN_ROOT/stages.log"; }
finish() {
  status=$?
  trap - EXIT
  if [[ -n "${monitor_pid:-}" ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
  stage "exit=$status"
  echo "$status" > "$RUN_ROOT/exit_code"
  exit "$status"
}
trap finish EXIT
stage install
uv sync --frozen
"$PYTHON" -c 'import torch,transformers,laya; print(torch.__version__,transformers.__version__,torch.cuda.is_available()); assert torch.cuda.is_available()'
uv pip freeze --python "$PYTHON" > "$RUN_ROOT/packages.txt"
git rev-parse HEAD > "$RUN_ROOT/code_commit.txt"
git status --short > "$RUN_ROOT/git_status_before_run.txt"
sha256sum uv.lock data/ai_slop/fold-1/* > "$RUN_ROOT/input_sha256.txt"
nvidia-smi -q > "$RUN_ROOT/hardware_full.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw --format=csv --loop=2 > "$RUN_ROOT/gpu_samples.csv" &
monitor_pid=$!
stage resolve_base
export LAYA_BASE
LAYA_BASE=$("$PYTHON" ai_slop/resolve_laya.py)
stage audit
"$PYTHON" ai_slop/audit_laya.py --base "$LAYA_BASE" --out "$RUN_ROOT/protocol_audit.json"
stage baseline
/usr/bin/time -v -o "$RUN_ROOT/baseline_time.txt" bash ai_slop/run_laya_zeroshot.sh
stage smoke
EPOCHS=1 RUN_ROOT="$RUN_ROOT/smoke" /usr/bin/time -v -o "$RUN_ROOT/smoke_time.txt" bash ai_slop/run_laya.sh
stage full_training
EPOCHS=8 /usr/bin/time -v -o "$RUN_ROOT/train_time.txt" bash ai_slop/run_laya.sh
stage verify
"$PYTHON" - <<'PY'
import json,os
from pathlib import Path
root=Path(os.environ['RUN_ROOT'])
baseline=[json.loads(line) for line in (root/'ai_slop_laya_zeroshot_fold1/preds.jsonl').read_text().splitlines()]
trained=[json.loads(line) for line in (root/'ai_slop_laya_fold1/preds.jsonl').read_text().splitlines()]
assert len(baseline)==len(trained)==48
assert [(row['reply_id'],row['gold']) for row in baseline]==[(row['reply_id'],row['gold']) for row in trained]
assert all(abs(sum(row['probs'])-1)<1e-5 for row in trained)
report=json.loads((root/'ai_slop_laya_fold1/train_report.json').read_text())
assert report['training']['epochs']==8
assert report['training']['max_len']==512
print('VERIFIED: 48 identical evaluation reply IDs and labels; 8 epochs; max_len=512')
PY
stage complete
