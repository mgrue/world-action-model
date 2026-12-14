# Closed loop for wam-v2

Labels: wayfinder:task
Status: open
Assignee:
Blocked by: 08-wam-v2-on-vae-v2.md
Parent: ../MAP.md

## Question

Does `wam-v2` pass the closed-loop gate on the v2 `gate` set (120 held-out Tracks: crashes, Pace ratio ≥ 0.85, Fork follow / outer balance), and how does it hold up in the robustness run? It runs next to the clean Expert and `wam-v1` as a privileged legacy Driver.

AFK through `wam.closedloop`: ≈ 46 min for the gate run (+20 % on v2), ≈ 3–3.5 h for robustness.

## Check

- The gate verdict and the robustness table, with the outward offset on arcs and the per-Look-Probe breakdown, linked from the ticket.
- On a FAIL: the failure modes named (crash locations, nose flips seen in imagined Frames), so the attribution fog on the map can graduate.
