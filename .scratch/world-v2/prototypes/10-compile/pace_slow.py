"""World v2 ticket 10 (compile): Pace ratio of the `slow` Saboteur on generated Tracks.

    uv run python .scratch/world-v2/prototypes/10-compile/pace_slow.py [V_CAP]

Clean Expert vs Expert with v_cap = V_CAP (default 5.0), 900 Ticks, first 120 prototype Tracks, episode k plays
Instruction k mod 3, Direction (k div 3) mod 2, seed 9_100_000 + k. Measured: v_cap 5 -> mean 0.844 (p5 0.810, p95 0.876);
v_cap 4.5 -> mean 0.765 (p5 0.731, p95 0.797).
"""
import json, sys, time
from dataclasses import replace
import numpy as np
sys.path.insert(0, ".scratch/world-v2/prototypes/05-expert")
import run as R
from toycar import CarEnv
from toycar.expert import Expert, ExpertParams, start_spec, INSTRUCTIONS
clean = ExpertParams(burst_peak=0.0); slow = replace(clean, v_cap=float(sys.argv[1]) if len(sys.argv) > 1 else 5.0)
specs = [json.loads(l) for l in open(".scratch/world-v2/prototypes/03-track-family/out/specs_n1000_spread0.35_keep0.2.jsonl")][:120]
def prog(spec, k, params):
    tr = R.GenTrack(spec); env = CarEnv(track=tr, max_steps=900)
    instr, d = INSTRUCTIONS[k % 3], ("cw", "ccw")[(k // 3) % 2]
    st, info = env.reset(9_100_000 + k, start_spec(instr, d))
    ex = Expert(tr, instr, params)
    ex.reset(9_100_000 + k, st, info)
    p = 0.0
    for _ in range(900):
        a = ex.act(st, info)
        res = env.step(a.executed)
        st, info = res.state, res.info; p = info.progress_m
        if res.terminated or res.truncated: break
    return p
t=time.time(); r=[]
for k, s in enumerate(specs):
    r.append(prog(s, k, slow) / prog(s, k, clean))
    if k % 20 == 19: print(f"{k+1}/{len(specs)} {time.time()-t:.0f}s", flush=True)
r=np.array(r); print("pace ratio slow: mean %.3f p5 %.3f p95 %.3f" % (r.mean(), np.percentile(r,5), np.percentile(r,95)))
