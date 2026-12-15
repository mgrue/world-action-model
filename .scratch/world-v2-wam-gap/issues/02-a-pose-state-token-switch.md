# A Pose State Token switch

Labels: wayfinder:task
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Build the **Pose State Token** (CONTEXT.md) as a `ModelConfig` switch of the v2 WAM, off by default: one extra Token holding lateral offset, relative heading (cos, sin) and speed. In training it reads them from Dataset v2's Track-relative labels. In the closed loop, a Policy with the switch on runs as a **privileged Driver** that reads them from the episode's State and Info, labelled so in reports, like the legacy `wam-v1`.

AFK. New code in `src/` with tests; no GPU budget beyond a smoke run.

- The Token count goes 194 → 195. Check what depends on it (`wam.model` stream layout, `wam.policy`, `wam.closedloop`, cards, `certify`).
- The Track-relative labels per Tick of a Window: look for the readout's label path (`EpisodeSet.labels`) before writing a new one.
- Normalise the fields (lateral in m, speed in m/s) as the Speed reading is.

## Check

- Tests: switch off gives bit-identical behaviour; switch on adds one Token, trains, and refuses to run as a Learned Driver.
- A 200-step smoke Run on `sup16` with the switch on, and a short closed-loop smoke (a few `dev` episodes) that shows the privileged label.
- `python -m wam.certify` still PASSES (or the reason it can't run, and the checks run instead).
