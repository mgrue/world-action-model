# Readout: 20261210-1018-vae-v2

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `9c4b034c0ae493ee…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.225 / 2.787 / 3.652 | 6.5 / 23.0 / 48.2 | 92.4 % | 0.0711 / 0.1758 | 3.66 | 175.2 |
| train Tracks × training Looks | 4096 | 0.196 / 1.863 / 3.470 | 6.2 / 21.3 / 44.3 | 95.1 % | 0.0241 / 0.0967 | 2.51 | 61.7 |
| train Tracks × held-out Looks | 4096 | 0.252 / 2.654 / 3.584 | 7.3 / 27.7 / 63.3 | 91.7 % | 0.0368 / 0.1402 | 6.40 | 152.4 |
| held-out Tracks × held-out Looks | 4096 | 0.291 / 2.955 / 3.744 | 7.7 / 29.1 / 69.4 | 89.1 % | 0.0720 / 0.1852 | 7.46 | 174.4 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.282 / 3.199 / 3.780 | 7.0 / 23.9 / 45.2 | 92.8 % | 0.0712 / 0.1760 | 3.66 | 175.5 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.259 / 2.783 / 3.634 | 7.1 / 25.3 / 58.7 | 90.7 % | 0.0723 / 0.1807 | 3.91 | 175.0 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.262 / 3.212 / 3.902 | 6.9 / 24.7 / 47.1 | 90.8 % | 0.0712 / 0.1775 | 5.79 | 175.1 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.343 / 2.769 / 3.622 | 9.3 / 46.2 / 94.4 | 82.8 % | 0.0782 / 0.1903 | 10.77 | 174.4 |
| Look Probe dim (held-out Tracks) | 4096 | 0.251 / 2.862 / 3.667 | 7.2 / 25.2 / 49.7 | 91.5 % | 0.0715 / 0.1831 | 3.67 | 174.9 |
| Look Probe bright (held-out Tracks) | 4096 | 0.245 / 2.790 / 3.668 | 7.0 / 25.2 / 50.4 | 91.2 % | 0.0734 / 0.1781 | 5.38 | 175.3 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.254 / 3.103 / 3.795 | 8.1 / 29.3 / 58.2 | 91.7 % | 0.0707 / 0.1770 | 4.06 | 175.1 |
| Look Probe decor (held-out Tracks) | 4096 | 0.346 / 2.538 / 3.493 | 8.1 / 32.8 / 75.4 | 82.3 % | 0.0744 / 0.1847 | 13.26 | 174.7 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.202 / 2.476 / 3.579 | 6.3 / 22.0 / 51.4 | 92.3 % | 0.0709 / 0.1745 | 4.29 | 174.3 |
| v1 colour Probe light_road (regression) | 4096 | 0.221 / 2.655 / 3.640 | 6.2 / 21.7 / 41.0 | 92.7 % | 0.0707 / 0.1739 | 3.29 | 175.1 |
| v1 colour Probe blue_car (regression) | 4096 | 0.241 / 2.938 / 3.641 | 6.5 / 21.6 / 45.5 | 92.7 % | 0.0708 / 0.1759 | 3.39 | 175.6 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.220 / 2.794 / 3.685 | 6.2 / 21.4 / 39.8 | 92.8 % | 0.0692 / 0.1758 | 3.06 | 175.4 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.033 / 2.569 / 3.167 | 15.3 / 37.6 / 56.6 | 92.4 % | 0.0711 / 0.1758 | 3.66 | 175.2 |
| ridge (gate cell, reported only) | 4096 | 0.977 / 1.919 / 2.104 | 15.2 / 29.9 / 58.7 | 79.9 % | 0.0829 / 0.1778 | 9.67 | 171.9 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 85.4 % | 4.6 / 17.8 | 4.4 / 16.6 | 0.177 / 0.580 | 0.188 / 0.614 |
| train Tracks × training Looks | 91.5 % | 4.1 / 15.5 | 4.2 / 15.5 | 0.166 / 0.573 | 0.175 / 0.613 |
| train Tracks × held-out Looks | 84.3 % | 5.4 / 23.5 | 4.7 / 22.1 | 0.199 / 0.702 | 0.212 / 0.780 |
| held-out Tracks × held-out Looks | 78.5 % | 5.7 / 28.3 | 4.9 / 25.5 | 0.204 / 0.789 | 0.219 / 0.890 |
| Look Probe cyan_car (held-out Tracks) | 73.4 % | 5.2 / 19.1 | 4.4 / 17.8 | 0.187 / 0.620 | 0.200 / 0.677 |
| Look Probe magenta_grass (held-out Tracks) | 84.7 % | 4.9 / 19.6 | 5.1 / 20.0 | 0.202 / 0.697 | 0.217 / 0.764 |
| Look Probe white_road (held-out Tracks) | 72.8 % | 5.6 / 20.9 | 4.0 / 15.8 | 0.173 / 0.584 | 0.186 / 0.628 |
| Look Probe checker_grass (held-out Tracks) | 81.3 % | 8.1 / 56.4 | 6.7 / 51.8 | 0.251 / 1.081 | 0.279 / 1.308 |
| Look Probe dim (held-out Tracks) | 83.5 % | 5.1 / 20.4 | 4.7 / 18.2 | 0.192 / 0.656 | 0.206 / 0.724 |
| Look Probe bright (held-out Tracks) | 83.1 % | 5.3 / 20.9 | 4.6 / 18.0 | 0.186 / 0.625 | 0.202 / 0.671 |
| Look Probe wedge_nose (held-out Tracks) | 80.4 % | 6.8 / 27.7 | 4.6 / 17.3 | 0.186 / 0.600 | 0.197 / 0.641 |
| Look Probe decor (held-out Tracks) | 82.0 % | 6.1 / 47.3 | 6.1 / 43.9 | 0.251 / 1.076 | 0.284 / 1.230 |
| v1 colour Probe brown_grass (regression) | 87.5 % | 4.5 / 17.0 | 4.2 / 16.4 | 0.165 / 0.540 | 0.176 / 0.566 |
| v1 colour Probe light_road (regression) | 85.7 % | 4.3 / 16.2 | 4.2 / 16.8 | 0.172 / 0.582 | 0.183 / 0.610 |
| v1 colour Probe blue_car (regression) | 80.9 % | 4.3 / 15.9 | 4.5 / 16.8 | 0.175 / 0.589 | 0.188 / 0.630 |
| v1 colour Probe no_kerb (regression) | 86.0 % | 4.1 / 15.6 | 4.3 / 16.2 | 0.169 / 0.579 | 0.182 / 0.616 |

**val: development split, no verdict (lateral p95 2.787 (≤ 0.25) m, p99 3.652 (≤ 0.5) m, rel. heading p95 23.0 (≤ 8.0)°, p99 48.2 (≤ 16.0)°; readout version 2, thresholds version 1)**
