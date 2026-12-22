# The write-up

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

What is the answer to the map's question, with numbers, and where does it go? Write `RESULTS.md` next to the map and a paragraph in PLAN.md. Graduated from the fog by [The winner on vae-v2](06-the-winner-on-vae-v2.md), which completed the diagnosis the destination asks for:

- **recipe** ([Scheme sweep](01-scheme-sweep-on-the-sup16-wam.md), [Recipe Screens](03-recipe-screens-on-sup16.md), [The Screen winner at full length](05-the-screen-winner-at-full-length.md), [DAgger on sup16](09-dagger-on-sup16.md)): on `sup16` the recipe was a large part of the gap (98.3 % → 22.5 % `gate` crashes, mostly from DAgger's recovery data);
- **State** ([A Pose State Token Run on sup16](04-a-pose-state-token-run-on-sup16.md)): not the gap, for crashes or the Fork;
- **Encoder** ([The winner on vae-v2](06-the-winner-on-vae-v2.md), [A pretrained Encoder kind and its readout screen](08-a-pretrained-encoder-kind-and-its-readout-screen.md)): for the label-free WAM the gap is the Encoder (front vs back of the car); frozen DINO doesn't close it.

Blocked by the two open tickets so the write-up records the best `gate` result the map reached; unblock it by hand if those are dropped. HITL only for the PLAN.md paragraph's wording.

## Comments

- 2026-12-22: unblocked by the user ("do the write up now"); tickets 11 and 12 stay open, to be decided later. If they run, the write-up gets an addendum.

### Resolution (2026-12-22)

Written: [RESULTS.md](../RESULTS.md) (commit 65099ca) and a paragraph "Side track: recipe, State or Encoder?" in PLAN.md §12, worded with the user (commit 1b077ee). The answer: on `sup16` the recipe was the larger gap (98.3 % → 22.5 % `gate` crashes, mostly from DAgger's recovery data); the missing State is not the gap (pose-r4 15.0 % crashes, 83.3 % followed); for the label-free WAM the gap is the Encoder (the same recipe on `vae-v2` keeps 4–6 % of the `sup16` gain, 95.8 % crashes), and frozen DINO doesn't close it. No WAM passes the `gate`; the best is the Pose State Token Run (15.0 %, a diagnostic). Tickets 11 and 12 stay open; if they run, RESULTS.md gets an addendum. No GPU time.
