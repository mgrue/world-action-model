"""One point on the dev set (60 episodes) at the default Scheme, through the CLI's sweep machinery.
The CLI has no single-point dev run, so this adds a one-point "sweep" (execute_k=1 = the default) in memory.
    uv run python .scratch/world-v2-wam-gap/prototypes/03-recipe-screens/dev.py <run-dir> --name <name>"""
import sys
from wam import closedloop as CL

CL.SWEEPS["default"] = ("execute_k", (1,))
sys.exit(CL.main(["eval", sys.argv[1], "--sweep", "default", *sys.argv[2:]]))
