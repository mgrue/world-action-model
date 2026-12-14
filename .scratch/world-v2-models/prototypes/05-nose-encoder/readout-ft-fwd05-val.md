# Readout: 20261214-0733-ft-fwd05

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `0cd1849bca023ae8…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.221 / 2.635 / 3.629 | 6.3 / 22.1 / 41.7 | 92.8 % | 0.0714 / 0.1750 | 3.22 | 175.8 |
| train Tracks × training Looks | 4096 | 0.185 / 1.318 / 3.433 | 5.9 / 20.8 / 41.0 | 95.5 % | 0.0232 / 0.0937 | 2.28 | 52.8 |
| train Tracks × held-out Looks | 4096 | 0.242 / 2.416 / 3.544 | 7.1 / 28.2 / 65.0 | 92.0 % | 0.0375 / 0.1359 | 6.06 | 155.3 |
| held-out Tracks × held-out Looks | 4096 | 0.279 / 2.957 / 3.705 | 7.5 / 30.9 / 66.8 | 89.7 % | 0.0739 / 0.1825 | 7.25 | 175.3 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.269 / 3.127 / 3.768 | 6.7 / 22.8 / 43.3 | 92.7 % | 0.0720 / 0.1725 | 3.20 | 175.7 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.263 / 2.672 / 3.654 | 7.1 / 25.3 / 51.3 | 91.2 % | 0.0741 / 0.1774 | 3.47 | 175.4 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.257 / 3.189 / 3.868 | 7.2 / 24.8 / 43.2 | 91.3 % | 0.0713 / 0.1765 | 4.67 | 175.9 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.388 / 2.687 / 3.583 | 10.0 / 53.1 / 94.5 | 82.8 % | 0.0790 / 0.1911 | 11.47 | 174.8 |
| Look Probe dim (held-out Tracks) | 4096 | 0.250 / 2.819 / 3.694 | 6.8 / 25.0 / 48.6 | 91.8 % | 0.0714 / 0.1776 | 3.35 | 175.9 |
| Look Probe bright (held-out Tracks) | 4096 | 0.244 / 2.839 / 3.671 | 6.9 / 24.0 / 48.2 | 91.3 % | 0.0721 / 0.1766 | 4.47 | 175.9 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.243 / 3.085 / 3.781 | 7.8 / 28.6 / 55.5 | 92.4 % | 0.0712 / 0.1749 | 3.48 | 175.6 |
| Look Probe decor (held-out Tracks) | 4096 | 0.303 / 2.517 / 3.430 | 7.9 / 31.7 / 72.0 | 83.8 % | 0.0738 / 0.1915 | 12.20 | 174.5 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.208 / 2.385 / 3.634 | 6.0 / 21.8 / 45.1 | 92.7 % | 0.0696 / 0.1709 | 3.35 | 175.7 |
| v1 colour Probe light_road (regression) | 4096 | 0.205 / 2.532 / 3.638 | 6.1 / 21.2 / 41.4 | 93.0 % | 0.0697 / 0.1703 | 2.87 | 175.8 |
| v1 colour Probe blue_car (regression) | 4096 | 0.227 / 2.824 / 3.616 | 6.3 / 21.6 / 42.4 | 93.1 % | 0.0717 / 0.1714 | 3.09 | 175.6 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.211 / 2.458 / 3.595 | 5.9 / 21.2 / 35.6 | 92.8 % | 0.0700 / 0.1756 | 2.69 | 176.1 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.011 / 2.550 / 3.260 | 15.2 / 38.1 / 58.3 | 92.8 % | 0.0714 / 0.1750 | 3.22 | 175.8 |
| ridge (gate cell, reported only) | 4096 | 0.980 / 1.919 / 2.099 | 15.2 / 30.0 / 58.4 | 81.2 % | 0.0831 / 0.1774 | 7.66 | 171.7 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 86.0 % | 4.3 / 16.8 | 4.2 / 16.1 | 0.174 / 0.590 | 0.189 / 0.643 |
| train Tracks × training Looks | 93.5 % | 4.1 / 14.1 | 3.9 / 15.4 | 0.168 / 0.549 | 0.176 / 0.598 |
| train Tracks × held-out Looks | 87.1 % | 5.3 / 24.7 | 4.7 / 24.6 | 0.194 / 0.711 | 0.212 / 0.805 |
| held-out Tracks × held-out Looks | 79.3 % | 5.6 / 28.2 | 4.9 / 29.4 | 0.198 / 0.787 | 0.216 / 0.894 |
| Look Probe cyan_car (held-out Tracks) | 76.5 % | 4.8 / 18.0 | 4.2 / 16.8 | 0.184 / 0.611 | 0.198 / 0.663 |
| Look Probe magenta_grass (held-out Tracks) | 85.4 % | 4.8 / 18.7 | 5.1 / 19.5 | 0.205 / 0.708 | 0.221 / 0.770 |
| Look Probe white_road (held-out Tracks) | 72.7 % | 5.3 / 20.0 | 3.9 / 15.3 | 0.168 / 0.561 | 0.181 / 0.597 |
| Look Probe checker_grass (held-out Tracks) | 81.2 % | 8.5 / 66.2 | 8.2 / 69.3 | 0.282 / 1.212 | 0.324 / 1.532 |
| Look Probe dim (held-out Tracks) | 83.9 % | 5.0 / 19.5 | 4.7 / 18.1 | 0.195 / 0.653 | 0.210 / 0.719 |
| Look Probe bright (held-out Tracks) | 84.0 % | 4.9 / 19.8 | 4.5 / 17.6 | 0.188 / 0.616 | 0.204 / 0.663 |
| Look Probe wedge_nose (held-out Tracks) | 81.2 % | 6.3 / 24.8 | 4.7 / 17.2 | 0.180 / 0.611 | 0.194 / 0.676 |
| Look Probe decor (held-out Tracks) | 82.1 % | 5.5 / 49.0 | 5.8 / 40.7 | 0.231 / 0.984 | 0.256 / 1.161 |
| v1 colour Probe brown_grass (regression) | 87.2 % | 4.2 / 16.3 | 4.0 / 15.9 | 0.168 / 0.556 | 0.179 / 0.576 |
| v1 colour Probe light_road (regression) | 87.5 % | 4.1 / 15.4 | 4.1 / 16.4 | 0.165 / 0.571 | 0.176 / 0.611 |
| v1 colour Probe blue_car (regression) | 83.6 % | 4.3 / 14.7 | 4.2 / 16.3 | 0.174 / 0.584 | 0.187 / 0.635 |
| v1 colour Probe no_kerb (regression) | 88.0 % | 3.9 / 14.8 | 4.1 / 15.6 | 0.169 / 0.595 | 0.184 / 0.637 |

**val: development split, no verdict (lateral p95 2.635 (≤ 0.4) m, p99 3.629 (≤ 0.8) m, rel. heading p95 22.1 (≤ 13.0)°, p99 41.7 (≤ 24.0)°; readout version 2, thresholds version 2)**
