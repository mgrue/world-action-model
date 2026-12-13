#!/bin/zsh
# Readout threshold revision: step-budget sweep for readout version 2 (decomposed joint head, 131,072 Frames).
# Reuses ticket 02's heads.py on its cached Frames / Latents (runs/proto-readout/); results append to
# runs/proto-readout/results.jsonl with tag "budget". Logs: runs/proto-readout/budget-*.log
cd "$(dirname $0)/../../../.."
H=.scratch/world-v2-models/prototypes/02-readout-recipe/heads.py
G=car_axis,road_axis,offset,theta
RUNS=("vae-v2 conv 16000" "vae-v2 conv 32000" "vae-v1 conv 32000" "pixels cnn 32000")
t0=$SECONDS; i=0
for r in $RUNS; do
  i=$((i+1)); set -- ${=r}
  echo "[$i/${#RUNS}] $1 $2 $3 steps  (elapsed $(( (SECONDS-t0)/60 )) min)"
  uv run python $H $1 $2 --joint --groups $G --n-train 131072 --steps $3 --tag budget > runs/proto-readout/budget-$1-$2-$3.log 2>&1
  grep -E "^  (gate|fresh|fitted)|done in" runs/proto-readout/budget-$1-$2-$3.log
done
echo "all done in $(( (SECONDS-t0)/60 )) min"
