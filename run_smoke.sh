#!/usr/bin/env bash
# Smoke test: synthetic scene -> CHM baseline -> instance eval.
# Stdout ends with exactly one number = primary metric (F1@0.5) for the
# autoresearch Verify contract.
set -euo pipefail
cd "$(dirname "$0")"
OUT=runs/smoke
mkdir -p "$OUT"
python3 src/build_scene.py --out "$OUT" --seed 42
python3 src/baseline_chm.py --scene "$OUT/scene.txt" --out "$OUT/pred.txt"
python3 src/evaluate.py --gt "$OUT/scene.txt" --pred "$OUT/pred.txt" --out "$OUT/metrics.json"
