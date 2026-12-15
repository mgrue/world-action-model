#!/bin/zsh
# The dev closed loops for all four Screens (queue.sh skipped them: train exits 1 on a FAIL verdict).
# Waits for queue.sh to finish, then runs each Screen that has a checkpoint.
D=.scratch/world-v2-wam-gap/prototypes/03-recipe-screens
LOG=runs/screens-sup16.log
until grep -q "all Screens done" $LOG; do sleep 30; done
t0=$(date +%s); i=0
for s in baseline novideo h8 big; do
  i=$((i+1)); run=$(ls -td runs/wam/*-screen-$s | head -1)
  [[ -f $run/checkpoint.pt ]] || { echo "[$i/4] dev $s: no checkpoint in $run" | tee -a $LOG; continue; }
  echo "[$i/4] dev $s started $(date +%H:%M), elapsed $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
  uv run python $D/dev.py $run --name screen-$s-dev >> $LOG 2>&1; rc=$?
  te=$(date +%s); echo "[$i/4] dev $s done (exit $rc), elapsed $(( (te-t0)/60 )) min, ETA ≈ $(( (te-t0)/i*(4-i)/60 )) min" | tee -a $LOG
done
echo "all dev runs done in $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
