"""Where a training step's time goes on this machine: render (CPU), encode (frozen Encoder), model step
(forward + backward + AdamW), per recipe. Also: train Frame count, and whether the Encoder gives the same
Latent for a Frame whatever the batch it is in (the precondition for a Latent cache).
    uv run python .scratch/world-v2-wam-gap/prototypes/10-parallel-rendering/timing.py [--device mps]"""
import sys, time
import numpy as np, torch
from wam import encoder as Enc, flow
from wam.closedloop import default_device
from wam.data import WindowSampler
from wam.model import ModelConfig, build
from wam.train import render_batch, to_batch, open_dataset, data_path, param_groups
from wam.runs import _sync

dev = torch.device(sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else default_device())
ENC = "runs/proto-nose/20261214-1213-sup16"
B, N = 32, 12
ds = open_dataset(data_path("data/step3-v2"), check=False)
tr = ds.split("train")
enc = Enc.load(ENC, device=dev)
print(f"device {dev}; train episodes {len(tr)}, train Frames {int((tr.arrays['length'].astype(np.int64) + 1).sum()):,}", flush=True)


def t(fn, n=N):
    fn(); _sync(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / n * 1000


for name, kw in [("baseline", {}), ("horizon 8", {"horizon": 8}), ("no video", {"video_stream": False}),
                 ("bigger network", {"d": 384, "depth": 12})]:
    cfg = ModelConfig(**kw)
    s = WindowSampler(tr, seed=0, stream=1, horizon=cfg.horizon, future_frames=cfg.future_frames)
    raw = render_batch(s.windows, s.indices(B))
    r_ms = t(lambda: render_batch(s.windows, s.indices(B)), 4)
    e_ms = t(lambda: to_batch(raw, enc, cfg, dev))
    batch = to_batch(raw, enc, cfg, dev)
    model = build(cfg, 0).to(dev); opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-4)
    gen = torch.Generator().manual_seed(0)

    def step():
        d = flow.draw(cfg, B, gen).to(dev)
        loss, _ = flow.loss(model, cfg, batch, d)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    m_ms = t(step)
    tot = r_ms + e_ms + m_ms
    print(f"{name:<15} frames/Window {3 + len(cfg.future_frames) if cfg.video_stream else 3:>2}  render {r_ms:6.1f} ms  "
          f"encode {e_ms:5.1f} ms  model step {m_ms:6.1f} ms  → serial {B / tot * 1000:5.1f} W/s, "
          f"render hidden {B / max(e_ms + m_ms, r_ms) * 1000:5.1f} W/s, no render+encode {B / m_ms * 1000:5.1f} W/s", flush=True)

# Latent of the same Frames encoded alone vs inside a bigger batch
w = WindowSampler(tr, seed=0, stream=1).windows
fr = np.stack([w[i]["obs_frames"] for i in range(64)])  # (64, 3, 64, 64, 3)
with torch.no_grad():
    a = enc.encode(torch.from_numpy(fr[:4])).cpu()
    b = enc.encode(torch.from_numpy(fr)).cpu()[:4]
print(f"Encoder batch-invariance: max |Δ| {float((a - b).abs().max()):.3g}, exactly equal {bool(torch.equal(a, b))}; "
      f"Latent {tuple(a.shape[2:])} {a.dtype}")
