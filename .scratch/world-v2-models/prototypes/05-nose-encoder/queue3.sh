#!/bin/zsh
# PROTOTYPE (ticket 05): round 3. Local class-map target (no pose labels), and the pose-supervised 16-channel CEILING diagnostic.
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
run ft-seg --seg 0.1
run sup16 --sup 1 --steps 10000 --workers 6
echo "=== $(date +%H:%M) done"
