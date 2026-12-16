#!/bin/bash
# The Screen winner at full length (world v2 WAM gap, ticket 05), on the rented CUDA machine:
# the bigger network (d=384, depth=12) on sup16 at 32k, then 64k steps, from the Latent cache.
# Closed loops (dev, gate) run on the Mac afterwards (Linux draws seeded Tracks differently).
#   nohup bash .scratch/world-v2-wam-gap/prototypes/05-winner-full-length/rented.sh > /dev/null 2>&1 < /dev/null &
LOG=runs/full-length-big.log
ENC=runs/proto-nose/20261214-1213-sup16
t0=$(date +%s); i=0
for steps in 32000 64000; do
  i=$((i+1)); ts=$(date +%s); k=$((steps/1000))k
  echo "[$i/2] big-$k started $(date +%H:%M), elapsed $(( (ts-t0)/60 )) min" | tee -a $LOG
  uv run python -m wam.policy train --name full-big-$k --encoder $ENC --data data/step3-v2 --steps $steps \
    --set d=384 --set depth=12 --latent-cache --device cuda >> $LOG 2>&1; rc=$?
  run=$(ls -td runs/wam/*-full-big-$k | head -1)
  echo "[$i/2] big-$k done in $(( ($(date +%s)-ts)/60 )) min (exit $rc; 1 = FAIL verdict, expected): $run" | tee -a $LOG
done
echo "all done in $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
