# The winner on vae-v2

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by: 05-the-screen-winner-at-full-length.md
Parent: ../MAP.md

## Question

Does the recipe that helped on `sup16` help the real, label-free Encoder? Train the winner's recipe on `checkpoints/vae-v2` at the length [The Screen winner at full length](05-the-screen-winner-at-full-length.md) used, and run the `gate` set. Compare with `wam-v2` (100 % crashes, median 1.7 s, steer vs lateral 0.02).

HITL. Budget ≈ 5–9 GPU-hours. If it passes the `gate`, it may be promoted under a new name with the user (a label-free WAM).

## Check

- §9 offline gates and the `gate` verdict next to `wam-v2` and the `sup16` winner.
- A reading: the share of the `sup16` improvement that carries to `vae-v2`.
- GPU time used.

## Comments

### Update from [DAgger on sup16](09-dagger-on-sup16.md) (2026-12-20)

The `sup16` winner is now the bigger network at 64k steps **plus three DAgger rounds** (`gate` crashes 77.5 % → 22.5 %), and that ticket's Check names DAgger on `vae-v2` as a next step. So "the winner's recipe" here includes the DAgger rounds, with `wam.dagger` and the rented runner (`prototypes/09-dagger/round.sh` takes any init Run; it needs the `vae-v2` Encoder in place of `sup16`). Training moves to the rented GPU; closed loops stay on the Mac. Open when claimed: whether to `gate` round 0 as well, and the number of rounds (`sup16` plateaued after 2).

### Plan (2026-12-21, agreed with the user)

The full `sup16` winner's recipe on `vae-v2`: round 0 = the bigger network from scratch at 64k steps on Dataset v2, then **3 DAgger rounds** on its own rollouts (`data/dagger-vae-v2/round-{1,2,3}`). `gate` for **round 0 and round 3**; `dev` after every round. Training and rollouts rented, closed loops on the Mac. Queue [prototypes/06-vae-v2/run.sh](../prototypes/06-vae-v2/run.sh), log `runs/vae-v2-winner.log`. Estimate: rented ≈ $1.8, Mac ≈ 7–8 h, ≈ 9–10 h wall clock.

Reading: the carried share = the drop in `gate` crashes from `wam-v2` (100 %) over the drop on `sup16` from its baseline (98.3 %), for round 0 (`sup16` 77.5 %, a drop of 20.8 points) and round 3 (22.5 %, 75.8 points); median crash Tick and followed alongside.

### Results (2026-12-22)

[Results](../prototypes/06-vae-v2/RESULTS.md). `gate`: round 0 crashes 99.2 % (median crash Tick 82), round 3 **95.8 %** (112; paired Δ +73.8 [+30, +119] vs round 0), FAIL; `wam-v2` 100 % (≈ 25), `sup16` round 3 22.5 % (900). Carried share of the `sup16` drop in crashes: 4 % (round 0), 6 % (round 3). DAgger gains only in round 1; rollouts crash early, so rounds hold 28–38k Windows (`sup16` 76–171k). Steer~lateral −0.02 (Expert −0.50, `sup16` r3 −0.23): no correction reflex. Mac ≈ 2.2 h; rented $2.08 (incl. two broken-CUDA hosts and two instances left running after a fetch-path bug in the queue, all fixed). Open with the user: the reading.

### Resolution (2026-12-22)

**For the label-free WAM the gap is the Encoder, not the recipe: the `sup16` winner's recipe (the bigger network at 64k steps plus three DAgger rounds) carries only 4–6 % of its improvement to `vae-v2`.** Reading agreed with the user. [Results](../prototypes/06-vae-v2/RESULTS.md).

| `gate` (120) | `wam-v2` | vae-v2 r0 | **vae-v2 r3** | `sup16` r3 |
|---|---|---|---|---|
| crashes | 100 % | 99.2 % | **95.8 %** [90.6, 98.2] | 22.5 % |
| median crash Tick | ≈ 25 | 82 | **112** | 900 |
| Pace | | 0.131 | 0.209 | 0.773 |
| steer~lateral (Expert ≈ −0.5) | 0.02 | −0.06 | −0.02 | −0.23 |

- The recipe and DAgger work when the WAM can read its pose (`sup16`); on `vae-v2` (readout lateral p95 2–3 m, nose 79–91 %) the steer doesn't respond to the lateral offset at all, and DAgger stalls after round 1 because its rollouts crash within 5–7 s (28–38k Windows a round vs 76–171k).
- No `gate` pass, so nothing to promote. Runs: `runs/wam/20261222-0235-vae-dagger-r3` (best label-free WAM so far), `runs/wam/20261221-2148-vae-big-64k`.
- GPU time: Mac ≈ 2.2 h; rented $2.08.

