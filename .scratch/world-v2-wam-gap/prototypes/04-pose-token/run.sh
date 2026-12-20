#!/bin/zsh
# A Pose State Token Run on sup16, on the DAgger setup (world v2 WAM gap, ticket 04), from the Mac:
#   A. rented: the bigger network with the Pose State Token, from scratch, 64k steps, Dataset v2 + DAgger rounds 1–3;
#   B. rented (while the Mac runs A's dev): one DAgger round by A's WAM (round 4), fine-tune 16k on rounds 1–4;
#   then on the Mac: B's dev and the 120-episode gate.
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/04-pose-token/run.sh
set -u
ENC=runs/proto-nose/20261214-1213-sup16
DEV=.scratch/world-v2-wam-gap/prototypes/03-recipe-screens/dev.py
LOG=runs/pose-sup16.log
D=data/step3-v2
R=(data/dagger-sup16/round-1 data/dagger-sup16/round-2 data/dagger-sup16/round-3)
R4=data/dagger-sup16-pose/round-4
DATA=($D/manifest.json $D/train.npz $D/val.npz $D/test.npz $D/train_specs.jsonl $D/val_specs.jsonl $D/test_specs.jsonl)
CPUS="echo cpus: nproc \$(nproc), usable \$(uv run python -c 'from wam.runs import usable_cpus; print(usable_cpus())'); free -g | head -2"
t0=$(date +%s)
el() { echo "$(( ($(date +%s)-t0)/60 )) min"; }

# -- A ------------------------------------------------------------------------------------------------
echo "[pose A] started $(date +%H:%M)" | tee -a $LOG
CMD="$CPUS; uv run python -m wam.latents build --encoder $ENC --data $D \
 && { uv run python -m wam.policy train --name pose-64k --encoder $ENC --data $D --steps 64000 \
      --set d=384 --set depth=12 --set pose_token=true --latent-cache --dagger ${R[*]} --dagger-frac 0.25 --device cuda; \
      ls runs/wam/*-pose-64k/checkpoint.pt; }"
uv run python -m wam.vast run --name pose-a --max-hours 3 --upload $DATA $ENC $R \
  --fetch "runs/wam/*-pose-64k" -- "$CMD" 2>&1 | tee -a $LOG
rc=${pipestatus[1]}
A=$(ls -td runs/wam/*-pose-64k 2>/dev/null | head -1)
echo "[pose A] rented part done (exit $rc) after $(el): ${A:-no Run}" | tee -a $LOG
[[ $rc -eq 0 && -f $A/checkpoint.pt ]] || exit 1

uv run python $DEV $A --name pose-64k-dev > runs/pose-64k-dev.log 2>&1 &
devA=$!
echo "[pose A] dev started on the Mac (log runs/pose-64k-dev.log)" | tee -a $LOG

# -- B ------------------------------------------------------------------------------------------------
echo "[pose B] started $(date +%H:%M): rollouts by $A" | tee -a $LOG
CMD="$CPUS; uv run python -m wam.latents build --encoder $ENC --data $D \
 && uv run python -m wam.dagger collect $A --round 4 --episodes 240 --out $R4 --device cuda \
 && { uv run python -m wam.policy train --name pose-r4 --init $A --data $D --latent-cache \
      --dagger ${R[*]} $R4 --dagger-frac 0.25 --steps 16000 --lr 1e-4 --warmup 500 --device cuda; \
      ls runs/wam/*-pose-r4/checkpoint.pt; }"
uv run python -m wam.vast run --name pose-b --max-hours 2.5 --upload $DATA $ENC $R $A \
  --fetch $R4 "runs/wam/*-pose-r4" -- "$CMD" 2>&1 | tee -a $LOG
rc=${pipestatus[1]}
B=$(ls -td runs/wam/*-pose-r4 2>/dev/null | head -1)
echo "[pose B] rented part done (exit $rc) after $(el): ${B:-no Run}" | tee -a $LOG

wait $devA
cat runs/pose-64k-dev.log >> $LOG
echo "[pose A] dev done after $(el)" | tee -a $LOG
[[ $rc -eq 0 && -f $B/checkpoint.pt ]] || exit 1
uv run python -m wam.dagger info $R4 | tee -a $LOG

# -- Mac: B's dev, then the gate ---------------------------------------------------------------------
uv run python $DEV $B --name pose-r4-dev >> $LOG 2>&1
echo "[pose B] dev done after $(el)" | tee -a $LOG
uv run python -m wam.closedloop eval $B >> $LOG 2>&1
echo "[pose B] gate done (exit $?; 1 = FAIL) after $(el)" | tee -a $LOG
