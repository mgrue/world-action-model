# Readout: 20261213-2205-ft-lam30

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `ebe1d18b67fee660…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.220 / 2.584 / 3.599 | 6.2 / 22.3 / 49.1 | 92.3 % | 0.0700 / 0.1748 | 3.62 | 175.3 |
| train Tracks × training Looks | 4096 | 0.188 / 1.751 / 3.448 | 5.6 / 21.1 / 44.0 | 95.2 % | 0.0248 / 0.0963 | 2.47 | 62.0 |
| train Tracks × held-out Looks | 4096 | 0.241 / 2.502 / 3.587 | 6.8 / 27.2 / 67.0 | 91.4 % | 0.0383 / 0.1371 | 6.25 | 153.2 |
| held-out Tracks × held-out Looks | 4096 | 0.290 / 2.773 / 3.692 | 7.3 / 30.0 / 74.8 | 88.7 % | 0.0731 / 0.1839 | 7.83 | 174.8 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.270 / 3.077 / 3.747 | 6.6 / 22.7 / 43.2 | 92.3 % | 0.0704 / 0.1744 | 3.54 | 175.5 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.258 / 2.462 / 3.556 | 6.8 / 25.2 / 64.1 | 90.6 % | 0.0744 / 0.1796 | 3.75 | 174.5 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.258 / 3.096 / 3.793 | 6.7 / 24.2 / 41.7 | 91.3 % | 0.0732 / 0.1786 | 5.52 | 175.7 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.353 / 2.585 / 3.543 | 9.0 / 48.0 / 91.6 | 81.0 % | 0.0763 / 0.1917 | 11.65 | 174.4 |
| Look Probe dim (held-out Tracks) | 4096 | 0.240 / 2.642 / 3.566 | 6.9 / 24.9 / 45.8 | 91.6 % | 0.0711 / 0.1804 | 3.58 | 174.9 |
| Look Probe bright (held-out Tracks) | 4096 | 0.243 / 2.785 / 3.653 | 6.5 / 24.7 / 53.3 | 91.4 % | 0.0719 / 0.1788 | 5.04 | 175.3 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.251 / 3.058 / 3.761 | 7.7 / 29.0 / 56.8 | 91.7 % | 0.0708 / 0.1762 | 4.03 | 174.9 |
| Look Probe decor (held-out Tracks) | 4096 | 0.337 / 2.461 / 3.369 | 7.9 / 33.9 / 76.8 | 82.7 % | 0.0735 / 0.1880 | 12.72 | 175.0 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.208 / 2.488 / 3.603 | 5.9 / 20.8 / 48.4 | 92.3 % | 0.0697 / 0.1742 | 4.11 | 174.6 |
| v1 colour Probe light_road (regression) | 4096 | 0.217 / 2.515 / 3.606 | 6.0 / 21.1 / 45.7 | 92.8 % | 0.0706 / 0.1732 | 3.19 | 175.4 |
| v1 colour Probe blue_car (regression) | 4096 | 0.226 / 2.798 / 3.587 | 6.0 / 21.2 / 46.9 | 92.5 % | 0.0707 / 0.1715 | 3.38 | 175.2 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.210 / 2.460 / 3.585 | 5.9 / 20.9 / 42.1 | 92.4 % | 0.0699 / 0.1768 | 2.95 | 175.5 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.035 / 2.554 / 3.201 | 14.9 / 37.5 / 59.8 | 92.3 % | 0.0700 / 0.1748 | 3.62 | 175.3 |
| ridge (gate cell, reported only) | 4096 | 0.980 / 1.919 / 2.099 | 15.2 / 29.9 / 58.5 | 79.8 % | 0.0833 / 0.1776 | 9.54 | 172.1 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 86.4 % | 4.1 / 16.4 | 4.4 / 15.8 | 0.181 / 0.593 | 0.192 / 0.631 |
| train Tracks × training Looks | 92.5 % | 3.9 / 14.7 | 3.9 / 15.0 | 0.164 / 0.554 | 0.173 / 0.595 |
| train Tracks × held-out Looks | 86.1 % | 4.9 / 22.7 | 4.7 / 22.6 | 0.195 / 0.745 | 0.209 / 0.786 |
| held-out Tracks × held-out Looks | 79.2 % | 5.2 / 26.2 | 5.1 / 25.8 | 0.206 / 0.824 | 0.222 / 0.897 |
| Look Probe cyan_car (held-out Tracks) | 76.1 % | 4.6 / 17.9 | 4.5 / 16.8 | 0.187 / 0.612 | 0.203 / 0.653 |
| Look Probe magenta_grass (held-out Tracks) | 86.3 % | 4.5 / 18.1 | 5.2 / 20.4 | 0.200 / 0.695 | 0.224 / 0.747 |
| Look Probe white_road (held-out Tracks) | 73.4 % | 5.1 / 19.3 | 4.0 / 15.6 | 0.169 / 0.573 | 0.184 / 0.611 |
| Look Probe checker_grass (held-out Tracks) | 81.3 % | 7.7 / 61.7 | 7.1 / 58.2 | 0.265 / 1.202 | 0.298 / 1.434 |
| Look Probe dim (held-out Tracks) | 85.3 % | 4.6 / 19.3 | 4.8 / 17.2 | 0.193 / 0.671 | 0.207 / 0.698 |
| Look Probe bright (held-out Tracks) | 83.6 % | 4.8 / 19.1 | 4.5 / 17.7 | 0.192 / 0.640 | 0.206 / 0.695 |
| Look Probe wedge_nose (held-out Tracks) | 81.5 % | 6.3 / 25.8 | 4.7 / 17.0 | 0.190 / 0.616 | 0.201 / 0.659 |
| Look Probe decor (held-out Tracks) | 83.3 % | 5.5 / 47.8 | 6.0 / 42.2 | 0.250 / 1.053 | 0.285 / 1.202 |
| v1 colour Probe brown_grass (regression) | 87.5 % | 4.1 / 15.5 | 4.2 / 16.1 | 0.168 / 0.541 | 0.180 / 0.577 |
| v1 colour Probe light_road (regression) | 86.7 % | 3.9 / 14.7 | 4.2 / 16.1 | 0.171 / 0.557 | 0.181 / 0.587 |
| v1 colour Probe blue_car (regression) | 83.8 % | 3.9 / 14.6 | 4.4 / 16.1 | 0.177 / 0.586 | 0.189 / 0.630 |
| v1 colour Probe no_kerb (regression) | 87.4 % | 3.7 / 14.1 | 4.3 / 15.8 | 0.174 / 0.581 | 0.184 / 0.629 |

**val: development split, no verdict (lateral p95 2.584 (≤ 0.4) m, p99 3.599 (≤ 0.8) m, rel. heading p95 22.3 (≤ 13.0)°, p99 49.1 (≤ 24.0)°; readout version 2, thresholds version 2)**
