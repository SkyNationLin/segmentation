#!/usr/bin/env bash
# TreeLearn pretrained inference on the smoke scene (isolated venv, TRACE-safe).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH=/home/server/anaconda3/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$ROOT/vendor/TreeLearn${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | awk '{print "gpu_mem_used_MiB_before:", $1}'
cd "$ROOT/vendor/TreeLearn"
"$ROOT/venv_mod/bin/python" tools/pipeline/pipeline.py --config configs/pipeline/smoke.yaml
