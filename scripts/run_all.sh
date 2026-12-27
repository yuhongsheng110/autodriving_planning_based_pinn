#!/usr/bin/env bash
# End-to-end pipeline for the PI-NMP autonomous-driving motion planner project.
# Requires data/raw/val/data/*.csv and data/raw/hd_maps/map_files/*.xml
# (see REPRODUCTION.md for download links).  Run inside the shared Docker image:
#   ./docker/run.sh bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

echo "=== 1. Preprocess Argoverse 1.1 forecasting scenarios -> ego-centric dataset ==="
$PY src/preprocess.py --workers 5 --max-total 32000 --seed 0

echo "=== 2. Classical baselines (CV, CTRV, centreline follower, sampling rollout) ==="
$PY src/run_baselines.py

echo "=== 3. Train PI-NMP (physics-informed losses) ==="
$PY src/train.py --name pi_nmp --epochs 18 --batch-size 32 --lr 3e-4 --seed 42

echo "=== 4. Ablation: imitation-only network (no physics loss) ==="
$PY src/train.py --name imitation_only --epochs 18 --batch-size 32 --lr 3e-4 --seed 42 --no-physics

echo "=== 5. Final analysis: figures, tables, latency ==="
$PY src/final_analysis.py
