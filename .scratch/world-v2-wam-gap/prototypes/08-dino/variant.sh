#!/bin/zsh
# Ticket 08, nose-aimed variant: DINOv2 ViT-S/14 reg4 (the best nose so far, 64 %), split PCA,
# block 8 of 12 (more local detail) and nearest-neighbour upscaling (the nose's pixels keep hard edges).
# Run under `caffeinate -i`. Logs to runs/dino-08-variant.log.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
LOG=runs/dino-08-variant.log
say() { print -r -- "[dino $(date +%H:%M)] $*" | tee -a $LOG; }
name=dinov2-s14-split-b8-nearest
say "build $name"
uv run python -m wam.dino build --name $name --model dinov2-s14 --pca split --block 8 --interp nearest >> $LOG 2>&1
run=$(ls -dt runs/dino/*-$name | head -1)
say "readout of $run"
uv run python -m wam.readout eval $run --split val >> $LOG 2>&1
ro=$(ls -dt runs/readout/*-$(basename $run) | head -1)
say "$name: $(uv run python -c "
import json,sys; c=json.load(open(sys.argv[1]+'/metrics.json'))['cells']['gate']; p=c['parts']
print(f\"lateral p95 {c['lateral_m']['p95']:.3f} m, rel heading p95 {c['rel_heading_deg']['p95']:.1f}°, nose {100*p['nose_acc']:.1f} %, branch {100*c['branch_acc']:.1f} %, lateral true dir p95 {p['lateral_true_dir_m']['p95']:.2f}, car axis p95 {p['car_axis_deg']['p95']:.1f}°\")" $ro)"
say "done"
