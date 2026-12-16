#!/bin/zsh
# One DAgger round (world v2 WAM gap, ticket 09), from the Mac:
#   1. on a rented RTX 4090 (`wam.vast run`): build the Latent cache, drive 240 rollouts with POLICY and label
#      them (`wam.dagger collect`), fine-tune POLICY 16k steps on Dataset v2 + rounds 1…N at 25 % DAgger Windows;
#      fetch the round's store and the fine-tuned Run, destroy the machine;
#   2. on the Mac: the 60-episode dev closed loop of the fine-tuned Run.
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/09-dagger/round.sh N runs/wam/<policy-run>
set -u
N=$1; POLICY=$2
ENC=runs/proto-nose/20261214-1213-sup16
DEV=.scratch/world-v2-wam-gap/prototypes/03-recipe-screens/dev.py
LOG=runs/dagger-sup16.log
ROUNDS=(); for ((i = 1; i <= N; i++)); do ROUNDS+=(data/dagger-sup16/round-$i); done
PREV=(); for ((i = 1; i < N; i++)); do PREV+=(data/dagger-sup16/round-$i); done  # (macOS `seq 1 0` counts down)
D=data/step3-v2
UP=($D/manifest.json $D/train.npz $D/val.npz $D/test.npz $D/train_specs.jsonl $D/val_specs.jsonl $D/test_specs.jsonl
    $ENC $POLICY $PREV)
CMD="echo cpus: nproc \$(nproc), os.cpu_count \$(uv run python -c 'import os; print(os.cpu_count())'), usable \$(uv run python -c 'from wam.runs import usable_cpus; print(usable_cpus())'); free -g | head -2; \
 uv run python -m wam.latents build --encoder $ENC --data $D \
 && uv run python -m wam.dagger collect $POLICY --round $N --episodes 240 --out data/dagger-sup16/round-$N --device cuda \
 && { uv run python -m wam.policy train --name dagger-r$N --init $POLICY --data $D --latent-cache \
      --dagger ${ROUNDS[*]} --dagger-frac 0.25 --steps 16000 --lr 1e-4 --warmup 500 --device cuda; \
      ls runs/wam/*-dagger-r$N/checkpoint.pt; }"
t0=$(date +%s)
echo "[round $N] started $(date +%H:%M): policy $POLICY" | tee -a $LOG
uv run python -m wam.vast run --name dagger-r$N --max-hours 2.5 --upload $UP \
  --fetch data/dagger-sup16/round-$N "runs/wam/*-dagger-r$N" -- "$CMD" 2>&1 | tee -a $LOG
rc=${pipestatus[1]}
run=$(ls -td runs/wam/*-dagger-r$N 2>/dev/null | head -1)
echo "[round $N] rented part done (exit $rc) in $(( ($(date +%s)-t0)/60 )) min: ${run:-no Run}" | tee -a $LOG
[[ $rc -eq 0 && -f $run/checkpoint.pt ]] || exit 1
uv run python -m wam.dagger info data/dagger-sup16/round-$N | tee -a $LOG
uv run python $DEV $run --name dagger-r$N-dev >> $LOG 2>&1
echo "[round $N] dev done (exit $?) in $(( ($(date +%s)-t0)/60 )) min total" | tee -a $LOG
