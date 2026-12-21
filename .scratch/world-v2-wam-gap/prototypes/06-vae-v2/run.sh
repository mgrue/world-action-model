#!/bin/zsh
# The winner on vae-v2 (world v2 WAM gap, ticket 06), from the Mac. The sup16 winner's recipe on the label-free
# Encoder `vae-v2`, agreed with the user: round 0 = the bigger network (d=384, depth 12) from scratch, 64k steps on
# Dataset v2; then 3 DAgger rounds (240 rollouts by the current WAM, Expert labels, fine-tune 16k steps at lr 1e-4
# on Dataset v2 + its own rounds 1…N at 25 % DAgger Windows). Training and rollouts on a rented RTX 4090
# (`wam.vast run`), one machine per step; closed loops on the Mac, one at a time, while the next step trains:
#   dev r0, gate r0, dev r1, dev r2, dev r3, gate r3.
#   caffeinate -i zsh .scratch/world-v2-wam-gap/prototypes/06-vae-v2/run.sh
set -u
cd "$(dirname "$0")/../../../.."
ENC=vae-v2
DEV=.scratch/world-v2-wam-gap/prototypes/03-recipe-screens/dev.py
LOG=runs/vae-v2-winner.log
D=data/step3-v2
STORE=data/dagger-vae-v2
DATA=($D/manifest.json $D/train.npz $D/val.npz $D/test.npz $D/train_specs.jsonl $D/val_specs.jsonl $D/test_specs.jsonl
      checkpoints/$ENC)
CPUS="echo cpus: nproc \$(nproc), usable \$(uv run python -c 'from wam.runs import usable_cpus; print(usable_cpus())'); free -g | head -2"
CACHE="uv run python -m wam.latents build --encoder $ENC --data $D"
# the Mac worker reads round results from the log, so a fresh start needs a fresh log
[[ -e $LOG ]] && mv $LOG ${LOG%.log}-$(date -r $LOG +%Y%m%d-%H%M).log
t0=$(date +%s)
el() { echo "$(( ($(date +%s)-t0)/60 )) min"; }
say() { print -r -- "$*" | tee -a $LOG; }

# -- Mac worker: closed loops in order, each as soon as its Run is there --------------------------------
runof() { grep -E "^\[vae r$1\] rented part done \(exit 0\)" $LOG 2>/dev/null | tail -1 | sed 's/.*: //'; }
failed() { grep -qE "^\[vae r$1\] rented part done \(exit [1-9]" $LOG 2>/dev/null; }
mac() {
  local k run
  for job in dev:0 gate:0 dev:1 dev:2 dev:3 gate:3; do
    k=${job#*:}
    until [[ -n "$(runof $k)" ]]; do failed $k && { say "[mac] round $k failed; Mac queue stops"; return 1; }; sleep 60; done
    run=$(runof $k)
    say "[mac] ${job%:*} of round $k started $(date +%H:%M): $run"
    if [[ ${job%:*} == dev ]]; then
      uv run python $DEV $run --name $(basename $run | cut -d- -f3-)-dev >> $LOG 2>&1
    else
      uv run python -m wam.closedloop eval $run >> $LOG 2>&1
    fi
    say "[mac] ${job%:*} of round $k done (exit $?; gate 1 = FAIL) after $(el)"
  done
}

# -- rented chain ------------------------------------------------------------------------------------
say "[vae] started $(date +%H:%M)"
mac & macpid=$!

CMD="$CPUS; $CACHE && { uv run python -m wam.policy train --name vae-big-64k --encoder $ENC --data $D --steps 64000 \
      --set d=384 --set depth=12 --latent-cache --device cuda; ls runs/wam/*-vae-big-64k/checkpoint.pt; }"
uv run python -m wam.vast run --name vae-r0 --max-hours 3 --upload $DATA --fetch "runs/wam/*-vae-big-64k" \
  -- "$CMD" 2>&1 | tee -a $LOG
rc=${pipestatus[1]}; P=$(ls -td runs/wam/*-vae-big-64k 2>/dev/null | head -1)
[[ -n $P && -f $P/checkpoint.pt ]] || rc=$(( rc ? rc : 1 ))
say "[vae r0] rented part done (exit $rc) after $(el): ${P:-no Run}"
(( rc == 0 )) || { wait $macpid; exit 1; }

PREV=()
for N in 1 2 3; do
  PREV_UP=($PREV); ROUNDS=($PREV $STORE/round-$N)
  CMD="$CPUS; $CACHE \
   && uv run python -m wam.dagger collect $P --round $N --episodes 240 --out $STORE/round-$N --device cuda \
   && { uv run python -m wam.policy train --name vae-dagger-r$N --init $P --data $D --latent-cache \
        --dagger ${ROUNDS[*]} --dagger-frac 0.25 --steps 16000 --lr 1e-4 --warmup 500 --device cuda; \
        ls runs/wam/*-vae-dagger-r$N/checkpoint.pt; }"
  say "[vae r$N] started $(date +%H:%M): rollouts by $P"
  uv run python -m wam.vast run --name vae-r$N --max-hours 2.5 --upload $DATA $P $PREV_UP \
    --fetch $STORE/round-$N "runs/wam/*-vae-dagger-r$N" -- "$CMD" 2>&1 | tee -a $LOG
  rc=${pipestatus[1]}; R=$(ls -td runs/wam/*-vae-dagger-r$N 2>/dev/null | head -1)
  [[ -n $R && -f $R/checkpoint.pt ]] || rc=$(( rc ? rc : 1 ))
  say "[vae r$N] rented part done (exit $rc) after $(el): ${R:-no Run}"
  (( rc == 0 )) || { wait $macpid; exit 1; }
  uv run python -m wam.dagger info $STORE/round-$N | tee -a $LOG
  P=$R; PREV=($ROUNDS)
done

wait $macpid
say "[vae] all done after $(el)"
