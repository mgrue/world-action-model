"""PROTOTYPE (ticket 05): `wam.readout` on a pilot Run whose VAE has z ≠ 16 channels per cell.

    uv run python .scratch/world-v2-models/prototypes/05-nose-encoder/readout_wide.py eval <run> --split val [readout args…]

Reads z from the Run's checkpoint, widens the `vae` kind in this process (pilot.set_z), then runs the unchanged harness.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pilot import set_z  # noqa: E402
from wam import compressor as C  # noqa: E402
from wam import readout  # noqa: E402

if __name__ == "__main__":
    run = Path(sys.argv[2])
    set_z(int(C._read_weights(run / "checkpoint.pt")["arch"]["z"]))
    sys.exit(readout.main(sys.argv[1:]))
