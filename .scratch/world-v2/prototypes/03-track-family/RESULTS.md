# Ticket 03 results: the random Track family

Prototype: `family.py` on top of research 02's `forkfirst.py` / `polyfillet.py` (in `../02-track-gen/`).

    uv run python .scratch/world-v2/prototypes/03-track-family/family.py 1000 --keep-convex 0.2 --sheet sheet_keep0.2.png

Settings (decided): Fork-first tangent polygon. Symmetric 3-arc Fork with b ~ U(5.5, 7) m, c ~ U(c_min(b), c_min(b) + 6) m, where c_min(b) is the shortest chord keeping ρ ≥ 4.5 m. K ~ {4..8} corners, fillet R ~ U(4.5, 12) m, capped by the available tangent length, reject if R < 4.5. Max corner deflection 120°. Interior centre h ~ U(10, 20) m, vertex-distance factor U(0.35, 1). Random rotation and placement. Road 2.5 m + 0.3 m kerb, fixed.

Checks: all radii ≥ 4.5 m, centreline in [3.5, 36.5]², clearance ≥ 8 m between points > 12.6 m apart along the Route, Island 2b − 5.6 ≥ 5.4 m, Route length in [60, 140] m. Convex-only Tracks are kept with probability 0.2 (draw seeded by `[seed, 99]`).

## Measured (1,000-Track batches; keep 0.2 stopped at the 500k-draw cap with 854 Tracks)

| | keep 1.0 (as drawn) | keep 0.3 | keep 0.2 (decided) |
|---|---|---|---|
| Tracks with a concave corner | 7 % | 18 % | 24.5 % |
| ms per accepted Track (incl. rejections) | 21 | 63 | 89 |
| acceptance | 0.70 % | 0.24 % | 0.17 % |
| K = 4 / 5 / 6 / 7 / 8 | 53 / 31 / 11 / 4.5 / 1.2 % | 48 / 29 / 13 / 8.5 / 1.8 % | 44 / 27 / 15 / 11 / 2.6 % |
| tightest corner p5 / p50 / p95 (m) | 4.51 / 4.66 / 5.10 | 4.51 / 4.65 / 5.06 | 4.51 / 4.64 / 5.07 |
| corner R p10 / p50 / p90 (m), share ≥ 8 m | 4.7 / 6.0 / 10.0, 28 % | 4.7 / 6.0 / 10.2, 27 % | 4.7 / 6.0 / 10.2, 27 % |
| Route length p5 / p50 / p95 (m) | 89 / 98 / 105 | 90 / 99 / 106 | 90 / 99 / 106 |
| Fork b / c median (m) | 6.1 / 18.2 | 6.1 / 18.2 | 6.1 / 18.2 |
| Track spec JSON | 570 B | 584 B | 594 B |
| `build(spec)` | 0.13 ms | 0.13 ms | 0.14 ms |

Rejections for keep 0.2, in 500k draws: fillet radius 249k, deflection > 120° 180k, too big for the frame 67k, convex thinned 2.6k, clearance 220, bounds 40.

Every accepted Track's spec survives a JSON round trip and rebuilds both Routes identically (same length, poses equal at 6 Stations to 1e-9).

Sampler knobs tried at 200 Tracks; none moved the concave share past 12 %, because a dent makes its neighbouring corners too sharp:
- vertex-distance factor lower bound 0.35 / 0.2 / 0.1;
- max deflection 135°;
- h ∈ [6, 14] m.

Planned Expert speed at the tightest corner (√(5R)) is ≈ 4.8 m/s on most Tracks, similar to the v1 Track's Fork arcs (4.875 m).

Files:
- `sheet_keep1.png`, `sheet_keep0.3.png`, `sheet_keep0.2.png`: 60 Tracks each at 64 × 64, grey road on green.
- `out/stats_*.json`: the numbers above.
- `out/specs_*.jsonl`: one Track spec per line.
