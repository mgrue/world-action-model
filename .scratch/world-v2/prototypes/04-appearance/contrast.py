"""Ticket 04 Q2: contrast of lit colours (brightness × white balance) over 4,000 sampled Looks.

    uv run python .scratch/world-v2/prototypes/04-appearance/contrast.py
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, looks as L
def lit(c, lk): return tuple(np.clip(np.array(c)*lk.brightness*np.array(lk.wb), 0, 255))
ls=[L.sample_look(1000+i) for i in range(4000)]
def stats(name, f):
    v=np.array([f(lk) for lk in ls]); print(f"{name:28s} p1 {np.percentile(v,1):5.1f} p5 {np.percentile(v,5):5.1f} p50 {np.median(v):5.1f}  <20: {np.mean(v<20)*100:4.1f}%  <25: {np.mean(v<25)*100:4.1f}%")
stats("lit body vs road", lambda lk: L.dE(lit(lk.body,lk),lit(lk.road,lk)))
stats("lit body vs grass", lambda lk: L.dE(lit(lk.body,lk),lit(lk.grass,lk)))
stats("lit nose vs body", lambda lk: L.dE(lit(lk.nose,lk),lit(lk.body,lk)))
stats("lit nose vs road", lambda lk: L.dE(lit(lk.nose,lk),lit(lk.road,lk)))
stats("lit nose vs grass", lambda lk: L.dE(lit(lk.nose,lk),lit(lk.grass,lk)))
stats("lit grass vs road", lambda lk: L.dE(lit(lk.grass,lk),lit(lk.road,lk)))
stats("min(car part vs road)", lambda lk: min(L.dE(lit(lk.nose,lk),lit(lk.road,lk)),L.dE(lit(lk.body,lk),lit(lk.road,lk))))
