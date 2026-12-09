"""Ticket 04 Q7: wam.carcheck pose estimator on sampled Looks, matching raw vs lit body / nose colours.

    uv run python .scratch/world-v2/prototypes/04-appearance/carcheck_lit.py
"""
import sys, math; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, looks as L
from dataclasses import replace
from wam import carcheck as CC
PX = 64/40
trs = L.tracks(60, start=20000)
rng = np.random.default_rng(1)
def lit_colour(c, lk, img_shape=(64,64)):
    flat = np.broadcast_to(np.array(c, float), (64,64,3))
    return L.light(flat, lk).astype(float)  # per-pixel lit colour incl. gradient
def est(frame, bg, lk, lit):
    f = frame.astype(float); diff = np.abs(f-bg.astype(float)).sum(-1)
    w = np.clip(diff/CC.FULL,0,1); w[diff<CC.CUTOFF]=0
    tot=w.sum()
    if tot<1: return None
    if lit: b, n = lit_colour(lk.body,lk), lit_colour(lk.nose,lk)
    else: b, n = np.array(lk.body,float), np.array(lk.nose,float)
    db=np.linalg.norm(f-b,axis=-1); dn=np.linalg.norm(f-n,axis=-1)
    wn=w*(dn<db); cx,cy=(w*CC._XS).sum()/tot,(w*CC._YS).sum()/tot
    if wn.sum()<0.2: return (cx/PX,cy/PX,None)
    nx,ny=(wn*CC._XS).sum()/wn.sum(),(wn*CC._YS).sum()/wn.sum()
    return cx/PX,cy/PX,math.atan2(ny-cy,nx-cx)
def run(name, mod=None, n=1500):
    res={True:[],False:[]}; pos=[]
    for i in range(n):
        routes=trs[i%len(trs)]; lk=L.sample_look(50000+i)
        if mod: lk=L.probe(mod, lk, routes)
        lab=L.labels_for(routes) if i < len(trs) or True else None
        bgs=L.background(lab, lk)
        pose=L.car_pose(routes, rng)
        fr=L.render(bgs,pose,lk)
        bg=L.light(bgs.reshape(64,4,64,4,3).mean(axis=(1,3)), lk)
        for lit in (False,True):
            p=est(fr,bg,lk,lit)
            if p is None or p[2] is None: e=180.0
            else: e=abs(math.degrees((p[2]-pose[2]+math.pi)%(2*math.pi)-math.pi))
            res[lit].append(e)
            if lit and p is not None: pos.append(math.hypot(p[0]-pose[0],p[1]-pose[1]))
    for lit in (False,True):
        e=np.array(res[lit]); print(f"{name:14s} {'lit' if lit else 'raw'}: heading err p50 {np.median(e):5.1f}° p95 {np.percentile(e,95):5.1f}° readable(≤{CC.READABLE_DEG}°) {np.mean(e<=CC.READABLE_DEG)*100:5.1f}%", end="")
        print(f"  pos err p95 {np.percentile(pos,95):.2f} m" if lit else "")
run("train", None)
for p in L.PROBES: run(p, p, 400)
