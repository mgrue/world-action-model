# Closed loop for wam-v2

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by: 08-wam-v2-on-vae-v2.md
Parent: ../MAP.md

## Question

Does `wam-v2` pass the closed-loop gate on the v2 `gate` set (120 held-out Tracks: crashes, Pace ratio ≥ 0.85, Fork follow / outer balance)? It runs next to the clean Expert and `wam-v1` as a privileged legacy Driver. **The robustness run happens only if the gate passes** ([wam-v2 on vae-v2](08-wam-v2-on-vae-v2.md): `wam-v2` fails the offline gates, steer RMSE 0.54).

AFK through `wam.closedloop`: ≈ 46 min for the gate run (+20 % on v2), ≈ 3–3.5 h for robustness.

## Check

- The gate verdict (and the robustness table, if it passes), with the outward offset on arcs and the per-Look-Probe breakdown, linked from the ticket.
- On a FAIL: the failure modes named (crash locations, nose flips seen in imagined Frames), so the attribution fog on the map can graduate.

## Comments

- 2026-12-14, runs: `runs/drive/20261214-2224-wam-v2` (`wam-v2` + Expert reference, 201 s, since every episode ends early), `runs/drive/20261214-2228-wam-v1` (privileged legacy Driver), `runs/drive/20261214-2231-saboteur-zero-steer` (a floor). Analysis scripts and the full write-up: [results](../prototypes/09-closed-loop-wam-v2/RESULTS.md).

### Resolution (2026-12-14)

**`wam-v2` FAILS the closed-loop gate on the v2 `gate` set: it crashes in 120 / 120 episodes** (CI 96.9–100 %), Pace ratio 0.026, 0.09 Fractional laps (the Expert: 0 %, 1.000, 3.57). `followed` 98.3 % passes only vacuously: one Passage in 120 episodes. Balance n/a. **No robustness run**, as agreed in [wam-v2 on vae-v2](08-wam-v2-on-vae-v2.md). So there's no per-Look-Probe breakdown either: the Probes are a robustness condition.

Failure modes:

1. **Immediate crashes.** Crash Tick median 25 (1.7 s; p10 / p90 0.6 / 3.6 s), against 16 for the zero-steer saboteur. 57 % on arcs, 61 % of those on the inside; 38 Island crashes.
2. **The steer ignores the pose.** Its correlation with the lateral offset is 0.02 (the Expert's is −0.62), and its sign agreement with the shadow Expert is 45 %, chance.
3. **It drives the Direction prior.** Mean steer ±0.40 by Direction against the data's ±0.28: the same sign convention, so not a bug, but harder than the data. It oversteers into the inside of arcs.
4. **Nose flips aren't the cause.** On the re-rendered Frames the car saw, the `vae-v2` readout reads the nose right on 86.5 % of Ticks. The steer agrees with the Expert just as often where the nose reads wrong (54 %) as where it reads right (52 %). The steer doesn't follow the pose the Latents carry.

**`wam-v1` is no reference on random Tracks.** Its privileged State is the absolute pose on the v1 Track. It also crashes in 120 / 120 episodes, sooner than `wam-v2` (median 17 Ticks, Pace 0.018), at near-full throttle, going off the outside. The informative references are the Expert, zero-steer and `sup16`.

For the attribution: the WAM didn't learn feedback from Latents that partly hold the pose (nose 86 %, lateral 0.62 m p95 with the true direction). That points at the WAM recipe or the State-free Observation, not only the Encoder. [A WAM on the pose-supervised Encoder](10-a-wam-on-the-pose-supervised-encoder.md) separates the two.
