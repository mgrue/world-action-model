# Readout: 20261213-2117-ft-nose

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `e571a332a5b5ab42…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.212 / 2.565 / 3.639 | 6.2 / 20.8 / 41.7 | 92.8 % | 0.0715 / 0.1790 | 3.23 | 175.1 |
| train Tracks × training Looks | 4096 | 0.184 / 1.628 / 3.485 | 5.7 / 20.2 / 46.7 | 95.0 % | 0.0244 / 0.0972 | 2.42 | 64.0 |
| train Tracks × held-out Looks | 4096 | 0.240 / 2.566 / 3.642 | 6.9 / 26.3 / 61.7 | 91.8 % | 0.0384 / 0.1361 | 6.25 | 154.7 |
| held-out Tracks × held-out Looks | 4096 | 0.276 / 2.849 / 3.700 | 6.9 / 27.6 / 64.7 | 89.1 % | 0.0716 / 0.1835 | 7.28 | 174.5 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.259 / 3.052 / 3.735 | 6.5 / 22.2 / 42.6 | 92.2 % | 0.0719 / 0.1753 | 3.24 | 175.5 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.253 / 2.628 / 3.626 | 6.9 / 24.5 / 52.1 | 90.6 % | 0.0736 / 0.1788 | 3.61 | 174.5 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.241 / 3.088 / 3.790 | 6.5 / 22.4 / 40.2 | 91.1 % | 0.0720 / 0.1777 | 5.20 | 175.5 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.333 / 2.584 / 3.618 | 8.6 / 44.9 / 83.3 | 82.5 % | 0.0753 / 0.1920 | 10.99 | 173.9 |
| Look Probe dim (held-out Tracks) | 4096 | 0.244 / 2.678 / 3.639 | 6.7 / 23.2 / 46.3 | 91.7 % | 0.0706 / 0.1825 | 3.23 | 174.7 |
| Look Probe bright (held-out Tracks) | 4096 | 0.229 / 2.704 / 3.618 | 6.6 / 23.9 / 46.6 | 91.5 % | 0.0728 / 0.1778 | 4.68 | 174.5 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.241 / 2.971 / 3.788 | 7.4 / 28.3 / 52.2 | 92.4 % | 0.0718 / 0.1784 | 3.65 | 174.9 |
| Look Probe decor (held-out Tracks) | 4096 | 0.315 / 2.514 / 3.396 | 7.6 / 31.2 / 73.7 | 83.4 % | 0.0735 / 0.1896 | 12.79 | 174.5 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.196 / 2.343 / 3.553 | 5.7 / 20.5 / 48.8 | 92.7 % | 0.0694 / 0.1745 | 3.53 | 174.6 |
| v1 colour Probe light_road (regression) | 4096 | 0.202 / 2.449 / 3.691 | 5.8 / 20.1 / 41.5 | 93.1 % | 0.0707 / 0.1710 | 3.00 | 175.0 |
| v1 colour Probe blue_car (regression) | 4096 | 0.222 / 2.861 / 3.651 | 6.0 / 20.4 / 43.8 | 92.7 % | 0.0715 / 0.1746 | 3.04 | 175.6 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.207 / 2.472 / 3.556 | 5.9 / 19.7 / 39.9 | 92.7 % | 0.0700 / 0.1783 | 2.73 | 175.1 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.033 / 2.548 / 3.152 | 14.9 / 37.6 / 57.8 | 92.8 % | 0.0715 / 0.1790 | 3.23 | 175.1 |
| ridge (gate cell, reported only) | 4096 | 0.979 / 1.919 / 2.104 | 15.2 / 29.9 / 58.5 | 80.3 % | 0.0828 / 0.1773 | 8.68 | 171.5 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 87.5 % | 3.9 / 15.4 | 4.4 / 16.1 | 0.173 / 0.579 | 0.186 / 0.620 |
| train Tracks × training Looks | 93.0 % | 3.6 / 13.9 | 4.0 / 16.2 | 0.160 / 0.551 | 0.170 / 0.583 |
| train Tracks × held-out Looks | 86.3 % | 4.8 / 21.9 | 4.6 / 22.8 | 0.193 / 0.722 | 0.208 / 0.786 |
| held-out Tracks × held-out Looks | 80.5 % | 4.8 / 23.8 | 4.9 / 24.4 | 0.202 / 0.758 | 0.217 / 0.848 |
| Look Probe cyan_car (held-out Tracks) | 77.5 % | 4.5 / 17.2 | 4.5 / 16.9 | 0.182 / 0.607 | 0.195 / 0.643 |
| Look Probe magenta_grass (held-out Tracks) | 85.9 % | 4.4 / 17.4 | 5.2 / 20.1 | 0.201 / 0.665 | 0.215 / 0.733 |
| Look Probe white_road (held-out Tracks) | 74.2 % | 4.9 / 18.4 | 4.0 / 15.2 | 0.171 / 0.548 | 0.179 / 0.581 |
| Look Probe checker_grass (held-out Tracks) | 82.7 % | 7.0 / 55.6 | 6.9 / 54.3 | 0.248 / 1.109 | 0.284 / 1.391 |
| Look Probe dim (held-out Tracks) | 85.7 % | 4.4 / 17.8 | 4.7 / 17.5 | 0.192 / 0.656 | 0.207 / 0.707 |
| Look Probe bright (held-out Tracks) | 85.5 % | 4.6 / 18.2 | 4.5 / 17.3 | 0.183 / 0.616 | 0.197 / 0.669 |
| Look Probe wedge_nose (held-out Tracks) | 83.0 % | 5.8 / 24.2 | 4.6 / 16.9 | 0.185 / 0.611 | 0.196 / 0.640 |
| Look Probe decor (held-out Tracks) | 83.8 % | 5.1 / 44.2 | 6.0 / 41.0 | 0.241 / 1.030 | 0.268 / 1.204 |
| v1 colour Probe brown_grass (regression) | 88.8 % | 3.8 / 14.8 | 4.2 / 16.2 | 0.168 / 0.535 | 0.174 / 0.561 |
| v1 colour Probe light_road (regression) | 88.1 % | 3.7 / 14.2 | 4.3 / 16.1 | 0.166 / 0.569 | 0.178 / 0.591 |
| v1 colour Probe blue_car (regression) | 85.2 % | 3.8 / 14.2 | 4.4 / 16.8 | 0.180 / 0.578 | 0.190 / 0.613 |
| v1 colour Probe no_kerb (regression) | 89.1 % | 3.4 / 13.4 | 4.4 / 15.8 | 0.170 / 0.582 | 0.182 / 0.618 |

**val: development split, no verdict (lateral p95 2.565 (≤ 0.4) m, p99 3.639 (≤ 0.8) m, rel. heading p95 20.8 (≤ 13.0)°, p99 41.7 (≤ 24.0)°; readout version 2, thresholds version 2)**
