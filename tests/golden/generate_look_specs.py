"""Write tests/golden/look_specs.jsonl: Look sets from the world v2 prototype (SPEC §3.5).

`toycar.look.look_set` must reproduce, for 20 (Look seed, Track spec) pairs, the Look specs that
the prototype `record.look_specs` (`.scratch/world-v2/prototypes/08-dataset/record.py`) gives. Run
once and commit the result:

    uv run python tests/golden/generate_look_specs.py

Each line: {"look_seed", "track": TrackSpec JSON, "looks": the prototype's dict, verbatim}. The
prototype's Look has no `sampler` field; every one of them is `look-1`.
"""

import json
import sys
from pathlib import Path

from toycar import V1_TRACK, WIDE_FORK, Track, draw_track

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / ".scratch/world-v2/prototypes/08-dataset"))
import record  # noqa: E402

LOOK_BLOCKS = (11_000_000, 12_000_000, 13_000_000)  # train / val / test Look seed blocks (§18 C10)


# Look seeds whose `white_road` Probe fails the contrast rules ≥ 50 times, so the rest of the Look
# is redrawn (found by search; ≈ 1 seed in 2,000 does this)
REDRAW_SEEDS = (11_007_712, 11_009_265)


def pairs():
    for k in range(18):
        yield LOOK_BLOCKS[k % 3] + 7919 * k, draw_track(0, k)
    yield REDRAW_SEEDS[0], V1_TRACK
    yield REDRAW_SEEDS[1], WIDE_FORK


if __name__ == "__main__":
    out = Path(__file__).with_name("look_specs.jsonl")
    with out.open("w") as f:
        for look_seed, spec in pairs():
            track = Track(spec)
            looks = record.look_specs(look_seed, (track.outer, track.inner))
            f.write(json.dumps({"look_seed": look_seed, "track": spec.to_json(), "looks": looks}) + "\n")
    print(f"wrote {out}")
