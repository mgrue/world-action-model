#!/bin/zsh
# Recipe Screens on sup16 (world v2 WAM gap, ticket 03). Run from the repo root:
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/03-recipe-screens/queue.sh
# Per Screen: 8k steps of training on sup16, then 60 dev episodes at the default Scheme.
D=.scratch/world-v2-wam-gap/prototypes/03-recipe-screens
LOG=runs/screens-sup16.log
ENC=runs/proto-nose/20261214-1213-sup16
typeset -A SETS
SETS=(baseline "" novideo "--set video_stream=false" h8 "--set horizon=8" big "--set d=384 --set depth=12")
ORDER=(baseline novideo h8 big)
t0=$(date +%s); i=0
for s in $ORDER; do
  i=$((i+1)); ts=$(date +%s)
  echo "[$i/4] Screen $s started $(date +%H:%M), elapsed $(( (ts-t0)/60 )) min" | tee -a $LOG
  uv run python -m wam.policy train --name screen-$s --encoder $ENC --data data/step3-v2 --steps 8000 ${=SETS[$s]} >> $LOG 2>&1; rc=$?
  run=$(ls -td runs/wam/*-screen-$s | head -1)
  echo "[$i/4] Screen $s trained in $(( ($(date +%s)-ts)/60 )) min (exit $rc): $run" | tee -a $LOG
  if [[ -f $run/checkpoint.pt ]]; then  # train exits 1 on a FAIL verdict, which every sup16 WAM gets
    uv run python $D/dev.py $run --name screen-$s-dev >> $LOG 2>&1
    echo "[$i/4] Screen $s dev done (exit $?)" | tee -a $LOG
  fi
  te=$(date +%s); per=$(( (te-t0)/i ))
  echo "[$i/4] Screen $s done in $(( (te-ts)/60 )) min, elapsed $(( (te-t0)/60 )) min, ETA ≈ $(( per*(4-i)/60 )) min (big Screen takes longer)" | tee -a $LOG
done
echo "all Screens done in $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
