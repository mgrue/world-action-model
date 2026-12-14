# Redraw the destination after the Encoder plateau

Labels: wayfinder:grilling
Status: open
Assignee: mgrue
Blocked by: 05-an-encoder-that-keeps-the-nose.md
Parent: ../MAP.md

## Question

[An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md) closed without an Encoder. No label-free recipe passes thresholds version 2, and the user ruled out pose-label heads. A pose-supervised 16 × 8 × 8 grid passes, which shows the format can hold the pose. **What does this map find its way to now?**

Branches to grill, one at a time:

- **A revised destination within world v2.** For example: answer "can a WAM drive held-out Tracks?" on a label-free Encoder that fails the readout (the closed loop judges, not the screen), or end the map on the negative Encoder result plus a write-up.
- **A fresh effort with world changes.** Zoom, an ego-centric crop or a bigger car would make the car and its nose more than a few pixels. These are out of scope here (world v2 is certified and fixed), so they'd mean a new map and a new world version, not a resumption.
- What happens to the open fog: `wam-v2`, closed loop on world v2, the comparison with the fixed-Track results, and the optional items.

## Check

The map's Destination, Not yet specified and Out of scope sections are rewritten with the user (or the map is closed and a successor named). Each fog patch is either kept, graduated, or ruled out of scope with a reason.
