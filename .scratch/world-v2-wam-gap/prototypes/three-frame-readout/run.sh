#!/bin/zsh
# The full three-Frame readout: vae-v2 (minutes), then DINOv3 (over an hour). Usage: run.sh CACHE_DIR (about 2.5 GB)
set -e
cd "$(git rev-parse --show-toplevel)"
for k in vae-v2 dinov3; do
  caffeinate -i uv run python -W ignore .scratch/world-v2-wam-gap/prototypes/three-frame-readout/readout3.py \
    --cache "$1" --encoders $k --build --fit --seeds 0 1
done
