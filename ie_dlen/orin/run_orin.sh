#!/usr/bin/env bash
# run_orin.sh — bounded launcher for train_big700 on the AGX Orin.
#
# Your dad's rule, made literal: the 700M trainer never runs naked.
# Every mode below wraps it in a memory hard cap (a cgroup), so when the
# model's ~13 GB resident state meets insufficient free DRAM, the OOM
# kill hits ONLY the trainer's cgroup — your other services are never
# candidates. Two containment layers cover both memory domains:
#   1. process/dram cap  -> docker --memory  |  systemd-run MemoryMax
#   2. gpu/unified cap   -> torch.cuda.set_per_process_memory_fraction
#                           (trainer itself: --cuda-frac 0.40)
#
# Memory math (fp32, 703.1M params): weights+grads+AdamW = 11.2 GB hard
# floor; + activations (batch 4 ~1.5 GB) + python/torch overhead ~1 GB
# => design peak ~13.5 GB. 0.40 of a 32 GB Orin = 12.8 GB; raise/lower
# to match what your services leave free (check with:  free -h  ;  jtop  )
#
# Usage:  bash run_orin.sh gpu    # fastest: Orin CUDA via host torch
#         bash run_orin.sh cpu    # docker CPU belt-and-braces route
# No f-strings anywhere; raw torch only.

set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STEPS=6000
BATCH=4
TAG=orin
CUDA_FRAC=0.40
MAXMEM=13g

cd "$REPO"

if [ "${1:-gpu}" = "gpu" ]; then
  echo "==> GPU mode: systemd-run scope (MemoryMax<=$MAXMEM) + --cuda-frac $CUDA_FRAC"
  # The Orin's working CUDA torch lives in the USER site-packages (see
  # logs/polish.log: /home/shashwath/.local/lib/python3.12/...), which
  # root would not see — so put it on PYTHONPATH explicitly and run the
  # interpreter as your user. Adjust SITE if your username differs.
  PYBIN=$(command -v python3.12 || command -v python3)
  SITE=/home/shashwath/.local/lib/python3.12/site-packages
  exec sudo systemd-run --collect --scope \
    -p MemoryMax="$MAXMEM" \
    -- sudo -u "$(logname 2>/dev/null || echo shashwath)" \
    env HOME="/home/shashwath" \
    PYTHONPATH="$REPO:$SITE" \
    "$PYBIN" -m ie_dlen.train_big700 \
    --steps "$STEPS" --batch "$BATCH" --cuda-frac "$CUDA_FRAC" \
    --tag "$TAG"
fi

if [ "$1" = "cpu" ]; then
  echo "==> CPU mode: docker (--memory=$MAXMEM, no swap) + plain --cpu"
  docker build -q -t big700-cpu ie_dlen/ >/dev/null || docker build -t big700-cpu ie_dlen/
  mkdir -p logs
  exec docker run --rm \
    --memory="$MAXMEM" --memory-swap="$MAXMEM" \
    -v "$PWD:/app" -w /app \
    big700-cpu \
    python -m ie_dlen.train_big700 \
    --steps "$STEPS" --batch "$BATCH" --cpu --tag "$TAG-cpu"
fi

echo "usage: bash $(basename "$0") [gpu|cpu]" >&2
exit 2
