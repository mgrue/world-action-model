# Readout: vae-v2

Split `test`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `2eed726a94a9996d…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.233 / 2.765 / 3.693 | 6.5 / 22.2 / 36.6 | 92.4 % | 0.0681 / 0.1720 | 3.48 | 174.6 |
| train Tracks × training Looks | 4096 | 0.196 / 1.863 / 3.470 | 6.2 / 21.3 / 44.3 | 95.1 % | 0.0241 / 0.0967 | 2.51 | 61.7 |
| train Tracks × held-out Looks | 4096 | 0.252 / 2.654 / 3.584 | 7.3 / 27.7 / 63.3 | 91.7 % | 0.0368 / 0.1402 | 6.40 | 152.4 |
| held-out Tracks × held-out Looks | 4096 | 0.280 / 2.974 / 3.737 | 7.4 / 27.0 / 60.1 | 88.8 % | 0.0701 / 0.1803 | 7.12 | 173.7 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.268 / 3.186 / 3.743 | 6.9 / 24.0 / 45.3 | 92.5 % | 0.0683 / 0.1762 | 3.38 | 174.8 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.261 / 2.781 / 3.674 | 7.3 / 25.0 / 47.6 | 89.6 % | 0.0760 / 0.1885 | 4.13 | 174.8 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.259 / 3.280 / 3.920 | 7.2 / 24.7 / 36.3 | 90.3 % | 0.0686 / 0.1753 | 5.58 | 174.6 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.356 / 2.794 / 3.712 | 8.8 / 45.7 / 84.8 | 82.6 % | 0.0703 / 0.1796 | 9.98 | 172.9 |
| Look Probe dim (held-out Tracks) | 4096 | 0.262 / 2.846 / 3.651 | 7.2 / 24.0 / 39.6 | 91.3 % | 0.0700 / 0.1727 | 3.38 | 174.4 |
| Look Probe bright (held-out Tracks) | 4096 | 0.250 / 2.981 / 3.773 | 6.9 / 24.5 / 42.3 | 90.8 % | 0.0697 / 0.1772 | 4.94 | 174.3 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.257 / 3.236 / 3.833 | 8.1 / 27.9 / 49.7 | 91.8 % | 0.0679 / 0.1724 | 3.99 | 174.5 |
| Look Probe decor (held-out Tracks) | 4096 | 0.337 / 2.497 / 3.365 | 8.1 / 30.8 / 63.3 | 83.0 % | 0.0700 / 0.1829 | 12.77 | 174.3 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.207 / 2.697 / 3.632 | 6.1 / 21.2 / 36.8 | 92.8 % | 0.0707 / 0.1734 | 3.54 | 174.7 |
| v1 colour Probe light_road (regression) | 4096 | 0.212 / 2.729 / 3.666 | 6.3 / 21.5 / 36.6 | 93.5 % | 0.0685 / 0.1713 | 3.13 | 174.8 |
| v1 colour Probe blue_car (regression) | 4096 | 0.243 / 3.089 / 3.750 | 6.4 / 22.0 / 37.3 | 92.7 % | 0.0677 / 0.1739 | 3.16 | 174.5 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.221 / 2.736 / 3.688 | 6.3 / 21.3 / 37.5 | 92.7 % | 0.0668 / 0.1701 | 2.89 | 174.5 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.022 / 2.577 / 3.209 | 15.6 / 36.7 / 52.9 | 92.4 % | 0.0681 / 0.1720 | 3.48 | 174.6 |
| ridge (gate cell, reported only) | 4096 | 0.990 / 1.940 / 2.115 | 15.4 / 29.8 / 52.2 | 79.4 % | 0.0791 / 0.1767 | 10.00 | 171.8 |
| predict-0 / majority class (gate cell) | 4096 | 0.976 / 1.914 / 2.054 | 15.3 / 29.5 / 51.3 | 72.9 % | 0.0832 / 0.1751 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 84.5 % | 4.5 / 16.7 | 4.4 / 16.1 | 0.184 / 0.589 | 0.196 / 0.619 |
| train Tracks × training Looks | 91.5 % | 4.1 / 15.5 | 4.2 / 15.5 | 0.166 / 0.573 | 0.175 / 0.613 |
| train Tracks × held-out Looks | 84.3 % | 5.4 / 23.5 | 4.7 / 22.1 | 0.199 / 0.702 | 0.212 / 0.780 |
| held-out Tracks × held-out Looks | 80.1 % | 5.4 / 23.6 | 4.9 / 21.4 | 0.205 / 0.736 | 0.222 / 0.788 |
| Look Probe cyan_car (held-out Tracks) | 74.3 % | 5.1 / 19.5 | 4.5 / 16.5 | 0.184 / 0.614 | 0.197 / 0.643 |
| Look Probe magenta_grass (held-out Tracks) | 82.9 % | 4.9 / 20.1 | 5.2 / 20.3 | 0.200 / 0.709 | 0.217 / 0.766 |
| Look Probe white_road (held-out Tracks) | 71.8 % | 5.5 / 20.2 | 4.1 / 15.2 | 0.170 / 0.576 | 0.182 / 0.617 |
| Look Probe checker_grass (held-out Tracks) | 79.7 % | 7.7 / 53.5 | 6.7 / 52.2 | 0.262 / 1.065 | 0.287 / 1.271 |
| Look Probe dim (held-out Tracks) | 83.2 % | 5.1 / 19.3 | 4.7 / 18.0 | 0.199 / 0.663 | 0.216 / 0.707 |
| Look Probe bright (held-out Tracks) | 81.6 % | 5.0 / 19.4 | 4.5 / 17.1 | 0.189 / 0.640 | 0.202 / 0.669 |
| Look Probe wedge_nose (held-out Tracks) | 79.7 % | 6.4 / 26.0 | 4.6 / 17.6 | 0.191 / 0.614 | 0.202 / 0.664 |
| Look Probe decor (held-out Tracks) | 81.1 % | 5.8 / 43.2 | 5.8 / 38.6 | 0.242 / 1.014 | 0.268 / 1.144 |
| v1 colour Probe brown_grass (regression) | 86.0 % | 4.3 / 16.0 | 4.2 / 15.2 | 0.168 / 0.534 | 0.177 / 0.563 |
| v1 colour Probe light_road (regression) | 85.1 % | 4.2 / 15.9 | 4.2 / 15.7 | 0.165 / 0.574 | 0.174 / 0.593 |
| v1 colour Probe blue_car (regression) | 80.7 % | 4.3 / 15.9 | 4.5 / 16.5 | 0.183 / 0.565 | 0.192 / 0.597 |
| v1 colour Probe no_kerb (regression) | 85.1 % | 3.9 / 14.8 | 4.3 / 16.1 | 0.173 / 0.594 | 0.186 / 0.627 |

**verdict: FAIL (lateral p95 2.765 (≤ 0.4) m, p99 3.693 (≤ 0.8) m, rel. heading p95 22.2 (≤ 13.0)°, p99 36.6 (≤ 24.0)°; readout version 2, thresholds version 2)**
