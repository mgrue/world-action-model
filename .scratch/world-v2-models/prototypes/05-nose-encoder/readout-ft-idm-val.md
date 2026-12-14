# Readout: 20261213-2256-ft-idm

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `c11ea43b7ad1237f…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.260 / 2.960 / 3.688 | 6.2 / 20.7 / 37.1 | 94.3 % | 0.0674 / 0.1682 | 1.97 | 178.0 |
| train Tracks × training Looks | 4096 | 0.225 / 2.538 / 3.558 | 5.7 / 20.8 / 41.3 | 95.8 % | 0.0254 / 0.0959 | 1.64 | 31.7 |
| train Tracks × held-out Looks | 4096 | 0.295 / 2.861 / 3.677 | 6.8 / 27.9 / 68.0 | 93.3 % | 0.0369 / 0.1355 | 5.19 | 167.7 |
| held-out Tracks × held-out Looks | 4096 | 0.342 / 2.988 / 3.657 | 7.3 / 29.5 / 77.1 | 91.6 % | 0.0689 / 0.1745 | 5.80 | 177.7 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.352 / 3.219 / 3.707 | 6.3 / 21.0 / 40.1 | 94.3 % | 0.0679 / 0.1707 | 1.99 | 178.3 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.301 / 2.973 / 3.668 | 6.8 / 24.8 / 52.8 | 93.0 % | 0.0676 / 0.1732 | 2.11 | 177.7 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.287 / 3.159 / 3.732 | 6.9 / 24.6 / 40.8 | 93.8 % | 0.0694 / 0.1733 | 2.69 | 177.7 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.488 / 2.777 / 3.489 | 9.4 / 56.4 / 91.2 | 86.9 % | 0.0751 / 0.1902 | 8.25 | 177.4 |
| Look Probe dim (held-out Tracks) | 4096 | 0.291 / 2.905 / 3.650 | 6.7 / 23.1 / 41.0 | 93.8 % | 0.0691 / 0.1756 | 1.77 | 178.1 |
| Look Probe bright (held-out Tracks) | 4096 | 0.289 / 3.015 / 3.627 | 6.7 / 23.7 / 45.6 | 93.5 % | 0.0666 / 0.1712 | 2.49 | 178.0 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.291 / 3.197 / 3.802 | 7.2 / 26.9 / 51.4 | 94.2 % | 0.0672 / 0.1692 | 2.19 | 178.0 |
| Look Probe decor (held-out Tracks) | 4096 | 0.403 / 2.760 / 3.506 | 8.2 / 38.4 / 78.7 | 85.6 % | 0.0719 / 0.1825 | 11.33 | 176.7 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.236 / 2.932 / 3.677 | 5.8 / 20.3 / 41.8 | 94.2 % | 0.0698 / 0.1685 | 2.10 | 178.3 |
| v1 colour Probe light_road (regression) | 4096 | 0.241 / 2.906 / 3.708 | 5.9 / 20.3 / 38.0 | 94.5 % | 0.0676 / 0.1657 | 1.82 | 178.3 |
| v1 colour Probe blue_car (regression) | 4096 | 0.268 / 3.082 / 3.696 | 6.1 / 21.4 / 41.0 | 94.2 % | 0.0679 / 0.1708 | 1.93 | 178.2 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.254 / 2.933 / 3.708 | 5.9 / 20.4 / 36.7 | 94.1 % | 0.0674 / 0.1680 | 1.84 | 178.4 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 0.985 / 2.640 / 3.394 | 10.7 / 32.7 / 55.0 | 94.3 % | 0.0674 / 0.1682 | 1.97 | 178.0 |
| ridge (gate cell, reported only) | 4096 | 0.976 / 1.915 / 2.089 | 14.2 / 30.0 / 57.2 | 83.6 % | 0.0778 / 0.1655 | 5.18 | 172.7 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 79.4 % | 3.7 / 14.3 | 4.4 / 16.7 | 0.189 / 0.631 | 0.207 / 0.677 |
| train Tracks × training Looks | 88.1 % | 3.5 / 13.1 | 3.9 / 16.1 | 0.181 / 0.591 | 0.195 / 0.632 |
| train Tracks × held-out Looks | 80.5 % | 4.6 / 19.8 | 4.8 / 24.9 | 0.218 / 0.763 | 0.235 / 0.872 |
| held-out Tracks × held-out Looks | 73.5 % | 4.6 / 23.0 | 5.2 / 28.1 | 0.217 / 0.830 | 0.237 / 0.972 |
| Look Probe cyan_car (held-out Tracks) | 64.6 % | 4.0 / 15.4 | 4.4 / 16.4 | 0.199 / 0.672 | 0.216 / 0.712 |
| Look Probe magenta_grass (held-out Tracks) | 79.5 % | 4.0 / 15.6 | 5.0 / 20.0 | 0.219 / 0.744 | 0.237 / 0.825 |
| Look Probe white_road (held-out Tracks) | 67.9 % | 5.0 / 18.3 | 4.1 / 15.3 | 0.177 / 0.584 | 0.191 / 0.627 |
| Look Probe checker_grass (held-out Tracks) | 75.3 % | 6.0 / 44.1 | 8.0 / 63.5 | 0.308 / 1.201 | 0.377 / 1.648 |
| Look Probe dim (held-out Tracks) | 78.6 % | 4.0 / 16.5 | 4.9 / 18.1 | 0.210 / 0.731 | 0.232 / 0.806 |
| Look Probe bright (held-out Tracks) | 77.1 % | 4.2 / 16.8 | 4.6 / 17.6 | 0.201 / 0.680 | 0.223 / 0.739 |
| Look Probe wedge_nose (held-out Tracks) | 74.9 % | 5.3 / 22.8 | 4.8 / 17.4 | 0.196 / 0.659 | 0.215 / 0.710 |
| Look Probe decor (held-out Tracks) | 75.0 % | 5.2 / 49.8 | 6.6 / 45.7 | 0.262 / 1.091 | 0.304 / 1.320 |
| v1 colour Probe brown_grass (regression) | 81.2 % | 3.6 / 13.8 | 4.3 / 15.6 | 0.177 / 0.577 | 0.190 / 0.623 |
| v1 colour Probe light_road (regression) | 81.1 % | 3.5 / 12.8 | 4.3 / 16.1 | 0.180 / 0.594 | 0.194 / 0.642 |
| v1 colour Probe blue_car (regression) | 78.1 % | 3.5 / 13.5 | 4.4 / 16.5 | 0.193 / 0.629 | 0.209 / 0.683 |
| v1 colour Probe no_kerb (regression) | 80.5 % | 3.3 / 12.5 | 4.4 / 16.9 | 0.188 / 0.635 | 0.204 / 0.693 |

**val: development split, no verdict (lateral p95 2.960 (≤ 0.4) m, p99 3.688 (≤ 0.8) m, rel. heading p95 20.7 (≤ 13.0)°, p99 37.1 (≤ 24.0)°; readout version 2, thresholds version 2)**
