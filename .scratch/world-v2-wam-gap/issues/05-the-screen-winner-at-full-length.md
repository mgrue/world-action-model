# The Screen winner at full length

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by: 03-recipe-screens-on-sup16.md
Parent: ../MAP.md

## Question

Does the winning recipe from [Recipe Screens on sup16](03-recipe-screens-on-sup16.md), trained long enough, pass the v2 `gate` on `sup16`? Train it for **64k steps** (the baseline loss was still falling at 32k), with the map's Scheme, and run the `gate` set.

HITL: step count and stopping are decided with the user if the budget is tight. Budget ≈ 8–9 GPU-hours. If no Screen beats the baseline, the user decides whether to run the baseline at 64k instead or skip this ticket.

## Check

- The loss curve next to the 32k baseline, the §9 offline gates, and the `gate` verdict with the crash modes.
- A reading: how much of the baseline's gap the recipe closes.
- GPU time used.
