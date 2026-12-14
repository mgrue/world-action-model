# Readout: 20261213-2343-ft-lam100

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `dd19a2098dde6e76…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.201 / 2.487 / 3.630 | 5.9 / 20.6 / 39.5 | 93.1 % | 0.0713 / 0.1767 | 3.15 | 175.4 |
| train Tracks × training Looks | 4096 | 0.177 / 1.369 / 3.420 | 5.6 / 19.9 / 40.5 | 95.0 % | 0.0248 / 0.0978 | 2.37 | 63.4 |
| train Tracks × held-out Looks | 4096 | 0.227 / 2.496 / 3.650 | 6.5 / 26.4 / 65.6 | 91.8 % | 0.0373 / 0.1358 | 6.13 | 153.6 |
| held-out Tracks × held-out Looks | 4096 | 0.264 / 2.812 / 3.665 | 6.8 / 27.9 / 65.1 | 89.6 % | 0.0725 / 0.1827 | 7.20 | 174.9 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.252 / 2.987 / 3.719 | 6.3 / 21.8 / 41.6 | 92.7 % | 0.0724 / 0.1758 | 3.18 | 175.5 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.253 / 2.576 / 3.668 | 6.7 / 24.0 / 56.3 | 90.5 % | 0.0751 / 0.1773 | 3.53 | 174.9 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.241 / 3.039 / 3.811 | 6.4 / 22.9 / 44.6 | 91.4 % | 0.0721 / 0.1775 | 4.96 | 175.6 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.333 / 2.504 / 3.544 | 8.9 / 46.9 / 97.2 | 82.3 % | 0.0763 / 0.1891 | 11.07 | 174.6 |
| Look Probe dim (held-out Tracks) | 4096 | 0.224 / 2.663 / 3.622 | 6.5 / 22.7 / 50.8 | 91.9 % | 0.0707 / 0.1767 | 3.11 | 174.4 |
| Look Probe bright (held-out Tracks) | 4096 | 0.221 / 2.686 / 3.696 | 6.2 / 22.8 / 48.6 | 91.7 % | 0.0717 / 0.1781 | 4.41 | 175.2 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.227 / 3.006 / 3.812 | 7.3 / 27.2 / 51.7 | 92.4 % | 0.0709 / 0.1760 | 3.56 | 175.4 |
| Look Probe decor (held-out Tracks) | 4096 | 0.297 / 2.479 / 3.426 | 7.2 / 31.2 / 78.3 | 83.8 % | 0.0738 / 0.1881 | 12.65 | 174.9 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.192 / 2.211 / 3.617 | 5.6 / 20.0 / 45.1 | 92.8 % | 0.0685 / 0.1746 | 3.48 | 173.9 |
| v1 colour Probe light_road (regression) | 4096 | 0.189 / 2.177 / 3.527 | 5.6 / 19.7 / 42.3 | 93.1 % | 0.0714 / 0.1731 | 2.91 | 175.0 |
| v1 colour Probe blue_car (regression) | 4096 | 0.210 / 2.645 / 3.624 | 5.8 / 20.4 / 42.0 | 93.1 % | 0.0702 / 0.1748 | 3.07 | 175.9 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.199 / 2.421 / 3.623 | 5.7 / 20.1 / 37.7 | 92.9 % | 0.0707 / 0.1779 | 2.72 | 175.1 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.036 / 2.571 / 3.221 | 14.6 / 38.1 / 58.7 | 93.1 % | 0.0713 / 0.1767 | 3.15 | 175.4 |
| ridge (gate cell, reported only) | 4096 | 0.978 / 1.919 / 2.102 | 15.2 / 29.9 / 58.4 | 80.4 % | 0.0830 / 0.1770 | 8.30 | 171.9 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 88.7 % | 3.8 / 14.8 | 4.2 / 15.7 | 0.164 / 0.577 | 0.176 / 0.618 |
| train Tracks × training Looks | 93.5 % | 3.6 / 13.6 | 3.9 / 14.8 | 0.156 / 0.537 | 0.164 / 0.570 |
| train Tracks × held-out Looks | 87.3 % | 4.6 / 22.5 | 4.6 / 21.7 | 0.185 / 0.692 | 0.197 / 0.757 |
| held-out Tracks × held-out Looks | 81.7 % | 4.8 / 23.5 | 4.7 / 22.5 | 0.197 / 0.748 | 0.215 / 0.827 |
| Look Probe cyan_car (held-out Tracks) | 79.0 % | 4.3 / 16.7 | 4.3 / 16.2 | 0.178 / 0.600 | 0.192 / 0.648 |
| Look Probe magenta_grass (held-out Tracks) | 86.5 % | 4.2 / 17.2 | 5.0 / 19.6 | 0.196 / 0.709 | 0.213 / 0.768 |
| Look Probe white_road (held-out Tracks) | 75.7 % | 4.9 / 17.6 | 3.9 / 15.0 | 0.169 / 0.545 | 0.180 / 0.589 |
| Look Probe checker_grass (held-out Tracks) | 83.3 % | 7.2 / 56.3 | 6.9 / 56.5 | 0.250 / 1.157 | 0.279 / 1.467 |
| Look Probe dim (held-out Tracks) | 86.9 % | 4.3 / 17.7 | 4.6 / 17.0 | 0.181 / 0.636 | 0.196 / 0.678 |
| Look Probe bright (held-out Tracks) | 86.3 % | 4.4 / 18.1 | 4.4 / 16.8 | 0.180 / 0.613 | 0.191 / 0.653 |
| Look Probe wedge_nose (held-out Tracks) | 83.5 % | 5.9 / 24.0 | 4.5 / 16.9 | 0.176 / 0.600 | 0.186 / 0.639 |
| Look Probe decor (held-out Tracks) | 84.9 % | 4.9 / 41.4 | 5.4 / 36.6 | 0.228 / 0.975 | 0.255 / 1.131 |
| v1 colour Probe brown_grass (regression) | 89.3 % | 3.8 / 14.3 | 4.1 / 15.9 | 0.163 / 0.533 | 0.172 / 0.554 |
| v1 colour Probe light_road (regression) | 89.5 % | 3.6 / 14.1 | 4.2 / 15.9 | 0.159 / 0.550 | 0.168 / 0.578 |
| v1 colour Probe blue_car (regression) | 86.5 % | 3.7 / 13.8 | 4.3 / 15.7 | 0.169 / 0.595 | 0.179 / 0.632 |
| v1 colour Probe no_kerb (regression) | 89.4 % | 3.5 / 13.2 | 4.3 / 15.4 | 0.166 / 0.574 | 0.178 / 0.615 |

**val: development split, no verdict (lateral p95 2.487 (≤ 0.4) m, p99 3.630 (≤ 0.8) m, rel. heading p95 20.6 (≤ 13.0)°, p99 39.5 (≤ 24.0)°; readout version 2, thresholds version 2)**
