#!/bin/zsh
# A WAM on DINOv3 (world v2 WAM gap, ticket 14): the one training Run, on a rented RTX 4090. Plan and cost cap
# (at most $1.15) approved by the user on 2026-12-25. The recipe is vae-big-64k's with only the Encoder changed, so
# the action normalisation is pinned to that Run's constants. One try; the closed loops follow by the ticket's rule.
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/14-dinov3-wam/run.sh
set -u
cd "$(git rev-parse --show-toplevel)"
ENC=runs/dino/20261220-2302-dinov3-s16-split
D=data/step3-v2
CAP=1.15
SPENT=$(uv run python -c 'from wam.vast import spent; print(spent())')
BUDGET=$(( SPENT + CAP ))  # wam.vast refuses a host whose worst case would pass this
CMD="echo cpus \$(nproc); free -g | head -2; uv run python -c 'import torch; torch.zeros(1, device=\"cuda\"); print(torch.cuda.get_device_name(0))' \
 && uv run python .scratch/world-v2-wam-gap/prototypes/14-dinov3-wam/preflight.py $ENC \
 && uv run python -m wam.latents build --encoder $ENC --data $D --device cuda \
 && { uv run python -m wam.policy train --name dino-big-64k --encoder $ENC --data $D --steps 64000 --set d=384 --set depth=12 \
      --set 'action_mean=[0.0,0.077]' --set 'action_std=[0.618,0.373]' --latent-cache --device cuda; \
      ls runs/wam/*-dino-big-64k/checkpoint.pt; }"
echo "spent \$$SPENT, cap \$$CAP"
uv run python -m wam.vast run --name dino-r0 --max-hours 2.5 --budget $BUDGET \
  --upload $D/manifest.json $D/{train,val,test}.npz $D/{train,val,test}_specs.jsonl $ENC \
  --fetch "runs/wam/*-dino-big-64k" -- "$CMD"
