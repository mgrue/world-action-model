#!/bin/zsh
# Scheme sweep on the sup16 WAM (world v2 WAM gap, ticket 01). Run from the repo root:
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/01-scheme-sweep/queue.sh
# Four sweeps on the dev set (60 episodes per point), one after another; progress and wall time per sweep.
RUN=runs/wam/20261214-2250-diag-sup16
LOG=runs/sweep-sup16.log
t0=$(date +%s); i=0
for s in replan samples steps cfg; do
  i=$((i+1)); ts=$(date +%s)
  echo "[$i/4] sweep $s started $(date +%H:%M), elapsed $(( (ts-t0)/60 )) min" | tee -a $LOG
  uv run python -m wam.closedloop eval $RUN --sweep $s --name sup16-sweep-$s >> $LOG 2>&1; rc=$?
  te=$(date +%s); done_n=$i; per=$(( (te-t0)/done_n )); left=$(( per*(4-done_n)/60 ))
  echo "[$i/4] sweep $s done in $(( (te-ts)/60 )) min (exit $rc), ETA ≈ $left min" | tee -a $LOG
done
echo "all sweeps done in $(( ($(date +%s)-t0)/60 )) min" | tee -a $LOG
