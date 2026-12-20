#!/bin/zsh
# Ticket 08: the `dino` Encoder kind on readout version 2 (val). Run under `caffeinate -i`.
#   1. DINOv3 ViT-S/16, split PCA  2. DINOv2 ViT-S/14 reg4, split PCA  3. the better one with plain PCA
set -euo pipefail
cd "$(dirname "$0")/../../../.."
LOG=runs/dino-08.log
say() { print -r -- "[dino $(date +%H:%M)] $*" | tee -a $LOG; }

one() {  # name model pca → readout run dir
  local name=$1 model=$2 pca=$3 run ro
  say "build $name ($model, $pca PCA)"
  uv run python -m wam.dino build --name $name --model $model --pca $pca >> $LOG 2>&1
  run=$(ls -dt runs/dino/*-$name | head -1)
  say "readout of $run"
  uv run python -m wam.readout eval $run --split val >> $LOG 2>&1
  ro=$(ls -dt runs/readout/*-$(basename $run) | head -1)
  say "$name: $(summary $ro)"
  print -r -- $ro
}
summary() {
  uv run python -c "
import json,sys; c=json.load(open(sys.argv[1]+'/metrics.json'))['cells']['gate']
print(f\"lateral p95 {c['lateral_m']['p95']:.3f} m, rel heading p95 {c['rel_heading_deg']['p95']:.1f}°, nose {100*c['parts']['nose_acc']:.1f} %, branch {100*c['branch_acc']:.1f} %\")" $1
}
lat() { uv run python -c "import json,sys; print(json.load(open(sys.argv[1]+'/metrics.json'))['cells']['gate']['lateral_m']['p95'])" $1 }

say "started"
R3=$(one dinov3-s16-split dinov3-s16 split | tail -1)
R2=$(one dinov2-s14-split dinov2-s14 split | tail -1)
if (( $(lat $R3) <= $(lat $R2) )); then best=(dinov3-s16); else best=(dinov2-s14); fi
one ${best}-plain $best plain > /dev/null
say "done"
