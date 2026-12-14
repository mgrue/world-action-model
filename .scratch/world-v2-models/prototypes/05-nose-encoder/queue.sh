#!/bin/zsh
# PROTOTYPE (ticket 05): round 1 pilots, each a 4k-step warm-start fine-tune of vae-v2, then readout version 2 on val.
cd "$(git rev-parse --show-toplevel)"
P=.scratch/world-v2-models/prototypes/05-nose-encoder/pilot.py
run() {  # name, pilot args…
  local name=$1; shift
  echo "=== $(date +%H:%M) pilot $name $*"
  caffeinate -i uv run --group viz python $P --name $name "$@" || return
  local r=$(ls -d runs/proto-nose/*-$name | tail -1)
  echo "=== $(date +%H:%M) readout $r"
  caffeinate -i uv run python -m wam.readout eval $r --split val --runs runs/proto-nose/readout > $r/readout-val.txt 2>&1
  grep -E "\(GATE\)|val:" $r/readout-val.txt
}
run ft-nose --nose-w 100
run ft-lam30
run ft-idm --idm 0.05
run ft-lam100 --lam 100
run ft-jepa --jepa 1 --idm 0.25
echo "=== $(date +%H:%M) done"
