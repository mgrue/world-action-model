#!/bin/zsh
# PROTOTYPE (ticket 05): round 2. VAE + forward prediction (two weights, warm-start 4k), and a 64-channel VAE from scratch.
cd "$(git rev-parse --show-toplevel)"
D=.scratch/world-v2-models/prototypes/05-nose-encoder
run() {  # name, pilot args…
  local name=$1; shift
  echo "=== $(date +%H:%M) pilot $name $*"
  caffeinate -i uv run --group viz python $D/pilot.py --name $name "$@" || return
  local r=$(ls -d runs/proto-nose/*-$name | tail -1)
  echo "=== $(date +%H:%M) readout $r"
  caffeinate -i uv run python $D/readout_wide.py eval $r --split val --runs runs/proto-nose/readout > $r/readout-val.txt 2>&1
  grep -E "\(GATE\)|val:" $r/readout-val.txt
}
run ft-fwd05 --fwd 0.05
run ft-fwd20 --fwd 0.2
run vae-z64 --init none --z 64 --steps 12000 --lr 1e-3
echo "=== $(date +%H:%M) done"
