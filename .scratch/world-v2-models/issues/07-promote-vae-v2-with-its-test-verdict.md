# Promote vae-v2 with its test verdict

Labels: wayfinder:task
Status: open
Assignee: mgrue
Blocked by: 06-redraw-the-destination-after-the-encoder-plateau.md
Parent: ../MAP.md

## Question

Promote `runs/vae/20261210-1018-vae-v2` to `checkpoints/vae-v2` (a new name, never overwritten) through the existing `wam.compressor` promote path, and run readout version 2 on `test` once. What is its verdict under thresholds version 2?

AFK. The verdict is expected to be FAIL ([An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md)). It's recorded as a finding, not a blocker ([Redraw the destination after the Encoder plateau](06-redraw-the-destination-after-the-encoder-plateau.md)).

## Check

- `checkpoints/vae-v2` committed, and it loads as `Encoder(kind="vae")`.
- The `test` readout report (gate cell, parts table, Look Probes) is linked from the ticket.
- The val-vs-test gap is noted, with `test` used only this once.
