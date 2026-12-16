#!/bin/zsh
# The Screen winner at full length (ticket 05): closed loops on the Mac for the Runs trained on the rented
# machine. Per Run: 60 dev episodes (as the Screens), then the 120-episode gate set (as the 32k baseline).
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/05-winner-full-length/eval-mac.sh runs/wam/<run> [...]
DEV=.scratch/world-v2-wam-gap/prototypes/03-recipe-screens/dev.py
LOG=runs/full-length-big-eval.log
t0=$(date +%s); i=0; n=$#
for run in "$@"; do
  i=$((i+1)); ts=$(date +%s); name=$(basename $run)
  echo "[$i/$n] $name dev started $(date +%H:%M), elapsed $(( (ts-t0)/60 )) min" | tee -a $LOG
  uv run python $DEV $run --name $name-dev >> $LOG 2>&1
  echo "[$i/$n] $name dev done (exit $?) in $(( ($(date +%s)-ts)/60 )) min; gate started $(date +%H:%M)" | tee -a $LOG
  uv run python -m wam.closedloop eval $run >> $LOG 2>&1
  te=$(date +%s)
  echo "[$i/$n] $name gate done (exit $?); this Run $(( (te-ts)/60 )) min, elapsed $(( (te-t0)/60 )) min, ETA ≈ $(( (te-t0)/i*(n-i)/60 )) min" | tee -a $LOG
done
echo "all closed loops done in $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
