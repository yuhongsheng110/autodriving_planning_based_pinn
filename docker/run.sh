#!/usr/bin/env bash
# Build (if needed) and run a command inside the shared PyTorch training container.
# Usage:
#   ./docker/run.sh                          # interactive shell
#   ./docker/run.sh python3 -c "import torch; print(torch.cuda.is_available())"
#   ./docker/run.sh bash scripts/run_all.sh
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="pinn-pytorch:2.4.0-cu121"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "[run.sh] image $IMAGE not found, building ..."
  docker build -t "$IMAGE" "$PROJ_DIR/docker"
fi

if [[ $# -eq 0 ]]; then
  exec docker run --rm -it --gpus all --ipc=host --shm-size=1g \
    -v "$PROJ_DIR":/workspace -w /workspace \
    -e PYTHONUNBUFFERED=1 -e MPLBACKEND=Agg \
    "$IMAGE" /bin/bash
fi

exec docker run --rm -i --gpus all --ipc=host --shm-size=1g \
  -v "$PROJ_DIR":/workspace -w /workspace \
  -e PYTHONUNBUFFERED=1 -e MPLBACKEND=Agg \
  "$IMAGE" "$@"
