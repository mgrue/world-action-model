#!/bin/zsh
# Wait for DAgger round N-1 (round.sh) to finish, then run round N from its fine-tuned Run.
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/09-dagger/chain.sh N
set -u
N=$1; P=$((N-1))
LOG=runs/dagger-sup16.log
D=.scratch/world-v2-wam-gap/prototypes/09-dagger
until grep -qE "^\[round $P\] (dev done|rented part done \(exit [1-9])" $LOG 2>/dev/null; do sleep 60; done
run=$(ls -td runs/wam/*-dagger-r$P 2>/dev/null | head -1)
if ! grep -q "^\[round $P\] dev done" $LOG || [[ ! -f $run/checkpoint.pt ]]; then
  echo "[chain] round $P did not finish cleanly; round $N not started" | tee -a $LOG
  exit 1
fi
echo "[chain] round $P done; starting round $N from $run at $(date +%H:%M)" | tee -a $LOG
zsh $D/round.sh $N $run
