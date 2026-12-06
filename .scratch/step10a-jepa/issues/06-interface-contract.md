# Interface contract

Labels: wayfinder:grilling
Status: open
Assignee:
Blocked by: 03-architecture-and-objective.md, 09-jepa-objective-that-keeps-the-car.md
Parent: ../MAP.md

## Question

What do the later WAM switch and the comparison rely on from `jepa-v1`?

- Feature grid: shape (C, 8, 8), dtype, per-channel normalisation (mean/std stored in the Checkpoint), which encoder output (context encoder on the full Frame vs target encoder).
- API: a frame encoder protocol shared with `wam.compressor.Compressor` (`load(name)`, `encode(frames)`, `encode_windows(batch)`, `latent_shape`), with `decode` absent for JEPA; how callers tell the two apart.
- Checkpoint format and card: weights kept (context/target encoder; predictor dropped?), arch, stats, provenance, code hash, check summary.
- The linear probe as a reusable component (fit, save, apply) for both encoders, including on predicted futures later.
- What the WAM will see: 2 × 2 tokens of 4C values; any constraint this puts on C.

Check: the API signatures, the Checkpoint file list and card fields, and a fake-input test showing a `jepa-v1`-shaped grid fits the WAM `patchify` path with only the in/out widths changed.

## Comments
- From 01: the Pose readout (MLP gate + ridge report, [01](01-linear-probe-on-vae-v1.md)) is the reusable component: fit on a frozen encoder's grid, save, apply (later also to predicted future grids). Input is the un-pooled C×8×8 grid.
- From 09: the kept output is the encoder's Linear 192 → 32 head on the full Frame, LayerNorm'd (what the Pose readout scored); there is no target encoder or predictor to keep, and the IDM head is discarded. The name (`jepa-v1` or a new one, e.g. `idm-v1`) is open on the map.
