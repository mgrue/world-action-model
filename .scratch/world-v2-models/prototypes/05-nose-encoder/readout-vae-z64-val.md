# Readout: 20261214-0912-vae-z64

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `00d7b6de896e833d…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.227 / 2.352 / 3.579 | 6.5 / 23.6 / 48.6 | 92.3 % | 0.0744 / 0.1794 | 3.25 | 175.2 |
| train Tracks × training Looks | 4096 | 0.197 / 1.561 / 3.455 | 6.2 / 22.3 / 56.6 | 94.8 % | 0.0258 / 0.1018 | 2.58 | 67.5 |
| train Tracks × held-out Looks | 4096 | 0.256 / 2.499 / 3.575 | 7.4 / 31.4 / 73.9 | 90.3 % | 0.0405 / 0.1414 | 6.55 | 153.3 |
| held-out Tracks × held-out Looks | 4096 | 0.291 / 2.675 / 3.639 | 8.0 / 32.2 / 74.2 | 87.6 % | 0.0752 / 0.1816 | 8.02 | 174.3 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.274 / 2.973 / 3.738 | 6.9 / 24.7 / 43.4 | 92.2 % | 0.0744 / 0.1789 | 3.25 | 173.9 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.259 / 2.578 / 3.548 | 7.1 / 25.3 / 52.0 | 90.7 % | 0.0754 / 0.1831 | 3.91 | 174.4 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.269 / 2.987 / 3.747 | 7.6 / 25.9 / 47.6 | 91.2 % | 0.0735 / 0.1814 | 4.47 | 175.3 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.437 / 2.426 / 3.411 | 11.2 / 57.8 / 98.7 | 69.6 % | 0.0790 / 0.1916 | 13.33 | 173.8 |
| Look Probe dim (held-out Tracks) | 4096 | 0.256 / 2.768 / 3.683 | 7.4 / 25.9 / 62.1 | 90.9 % | 0.0755 / 0.1814 | 3.34 | 174.9 |
| Look Probe bright (held-out Tracks) | 4096 | 0.244 / 2.623 / 3.681 | 7.2 / 26.1 / 54.2 | 91.0 % | 0.0756 / 0.1826 | 4.31 | 174.0 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.270 / 3.140 / 3.772 | 8.3 / 31.0 / 62.6 | 91.4 % | 0.0748 / 0.1806 | 3.75 | 174.4 |
| Look Probe decor (held-out Tracks) | 4096 | 0.325 / 2.391 / 3.307 | 7.9 / 33.7 / 74.1 | 83.9 % | 0.0744 / 0.1842 | 12.33 | 174.7 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.213 / 2.397 / 3.634 | 6.4 / 22.9 / 48.8 | 92.6 % | 0.0713 / 0.1723 | 3.62 | 174.9 |
| v1 colour Probe light_road (regression) | 4096 | 0.212 / 2.274 / 3.535 | 6.3 / 23.0 / 45.4 | 93.0 % | 0.0708 / 0.1796 | 2.98 | 174.9 |
| v1 colour Probe blue_car (regression) | 4096 | 0.231 / 2.734 / 3.669 | 6.3 / 22.6 / 44.9 | 92.4 % | 0.0743 / 0.1786 | 3.20 | 175.1 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.223 / 2.337 / 3.521 | 6.3 / 22.1 / 44.1 | 92.6 % | 0.0725 / 0.1807 | 2.86 | 175.0 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.004 / 2.543 / 3.265 | 15.1 / 35.3 / 60.7 | 92.3 % | 0.0744 / 0.1794 | 3.25 | 175.2 |
| ridge (gate cell, reported only) | 4096 | 0.981 / 1.945 / 2.178 | 15.1 / 30.4 / 59.9 | 81.9 % | 0.0828 / 0.1799 | 5.71 | 171.3 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 87.8 % | 4.5 / 17.1 | 4.6 / 17.4 | 0.182 / 0.620 | 0.196 / 0.672 |
| train Tracks × training Looks | 93.2 % | 4.4 / 15.5 | 4.1 / 15.1 | 0.174 / 0.583 | 0.186 / 0.617 |
| train Tracks × held-out Looks | 87.2 % | 5.5 / 25.3 | 4.9 / 29.1 | 0.205 / 0.775 | 0.226 / 0.878 |
| held-out Tracks × held-out Looks | 81.3 % | 5.8 / 28.6 | 5.4 / 33.0 | 0.210 / 0.846 | 0.232 / 0.984 |
| Look Probe cyan_car (held-out Tracks) | 76.9 % | 4.9 / 19.0 | 4.7 / 17.2 | 0.187 / 0.645 | 0.203 / 0.706 |
| Look Probe magenta_grass (held-out Tracks) | 85.8 % | 4.8 / 19.3 | 5.2 / 20.0 | 0.201 / 0.710 | 0.220 / 0.758 |
| Look Probe white_road (held-out Tracks) | 75.0 % | 5.7 / 20.6 | 4.4 / 16.1 | 0.180 / 0.616 | 0.195 / 0.656 |
| Look Probe checker_grass (held-out Tracks) | 80.5 % | 9.7 / 69.3 | 10.0 / 74.6 | 0.302 / 1.310 | 0.368 / 1.722 |
| Look Probe dim (held-out Tracks) | 84.6 % | 5.4 / 20.8 | 4.9 / 18.8 | 0.201 / 0.692 | 0.217 / 0.767 |
| Look Probe bright (held-out Tracks) | 85.4 % | 5.1 / 20.7 | 4.8 / 17.9 | 0.192 / 0.674 | 0.208 / 0.718 |
| Look Probe wedge_nose (held-out Tracks) | 81.2 % | 6.7 / 27.7 | 5.0 / 18.4 | 0.198 / 0.638 | 0.211 / 0.690 |
| Look Probe decor (held-out Tracks) | 83.1 % | 6.0 / 45.6 | 6.2 / 43.3 | 0.248 / 1.030 | 0.281 / 1.171 |
| v1 colour Probe brown_grass (regression) | 88.9 % | 4.3 / 17.1 | 4.4 / 16.9 | 0.175 / 0.575 | 0.188 / 0.609 |
| v1 colour Probe light_road (regression) | 88.8 % | 4.4 / 16.2 | 4.5 / 17.0 | 0.174 / 0.588 | 0.188 / 0.631 |
| v1 colour Probe blue_car (regression) | 84.3 % | 4.2 / 15.9 | 4.6 / 17.0 | 0.183 / 0.615 | 0.192 / 0.660 |
| v1 colour Probe no_kerb (regression) | 89.1 % | 4.0 / 14.8 | 4.5 / 17.0 | 0.180 / 0.627 | 0.197 / 0.667 |

**val: development split, no verdict (lateral p95 2.352 (≤ 0.4) m, p99 3.579 (≤ 0.8) m, rel. heading p95 23.6 (≤ 13.0)°, p99 48.6 (≤ 24.0)°; readout version 2, thresholds version 2)**
