# Readout: 20261214-1123-ft-seg

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `2e98ae18312f7b0d…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.224 / 2.860 / 3.751 | 6.1 / 21.7 / 38.5 | 96.7 % | 0.0618 / 0.1635 | 2.02 | 176.4 |
| train Tracks × training Looks | 4096 | 0.198 / 2.195 / 3.555 | 5.9 / 20.4 / 41.0 | 97.0 % | 0.0185 / 0.0725 | 1.75 | 42.9 |
| train Tracks × held-out Looks | 4096 | 0.273 / 2.698 / 3.676 | 7.1 / 29.0 / 65.9 | 94.8 % | 0.0292 / 0.1127 | 4.35 | 156.2 |
| held-out Tracks × held-out Looks | 4096 | 0.305 / 3.042 / 3.832 | 7.5 / 31.0 / 62.3 | 93.8 % | 0.0635 / 0.1700 | 5.31 | 176.2 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.292 / 3.242 / 3.816 | 6.4 / 23.0 / 42.0 | 96.4 % | 0.0614 / 0.1618 | 2.14 | 176.2 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.282 / 2.900 / 3.690 | 6.6 / 22.8 / 42.7 | 96.1 % | 0.0642 / 0.1677 | 2.11 | 176.4 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.270 / 3.205 / 3.921 | 7.2 / 24.9 / 40.5 | 95.7 % | 0.0662 / 0.1764 | 2.92 | 176.5 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.470 / 2.735 / 3.547 | 11.1 / 61.1 / 100.1 | 82.8 % | 0.0718 / 0.1851 | 9.79 | 174.7 |
| Look Probe dim (held-out Tracks) | 4096 | 0.258 / 3.012 / 3.780 | 6.8 / 23.9 / 40.3 | 96.7 % | 0.0640 / 0.1618 | 2.03 | 175.8 |
| Look Probe bright (held-out Tracks) | 4096 | 0.239 / 2.956 / 3.681 | 6.5 / 23.6 / 45.8 | 96.1 % | 0.0642 / 0.1699 | 2.57 | 176.1 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.253 / 3.232 / 3.906 | 7.6 / 27.7 / 46.0 | 96.2 % | 0.0612 / 0.1644 | 2.31 | 176.2 |
| Look Probe decor (held-out Tracks) | 4096 | 0.350 / 2.718 / 3.551 | 8.2 / 39.3 / 83.6 | 91.6 % | 0.0630 / 0.1763 | 10.46 | 175.6 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.214 / 2.836 / 3.772 | 6.2 / 22.5 / 45.6 | 96.0 % | 0.0621 / 0.1614 | 2.52 | 176.6 |
| v1 colour Probe light_road (regression) | 4096 | 0.215 / 2.812 / 3.691 | 5.8 / 19.4 / 34.2 | 97.0 % | 0.0614 / 0.1599 | 2.01 | 176.2 |
| v1 colour Probe blue_car (regression) | 4096 | 0.260 / 3.209 / 3.876 | 6.0 / 20.8 / 36.5 | 96.5 % | 0.0614 / 0.1631 | 1.97 | 176.4 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.214 / 2.812 / 3.725 | 5.6 / 19.5 / 34.5 | 96.8 % | 0.0612 / 0.1636 | 1.92 | 176.3 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 0.986 / 2.423 / 3.134 | 15.1 / 36.0 / 61.9 | 96.7 % | 0.0618 / 0.1635 | 2.02 | 176.4 |
| ridge (gate cell, reported only) | 4096 | 0.975 / 1.919 / 2.089 | 15.2 / 29.9 / 58.1 | 82.8 % | 0.0817 / 0.1766 | 4.41 | 172.5 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 82.2 % | 4.6 / 17.1 | 3.4 / 12.5 | 0.172 / 0.552 | 0.184 / 0.599 |
| train Tracks × training Looks | 89.4 % | 4.4 / 15.8 | 3.2 / 12.1 | 0.163 / 0.538 | 0.175 / 0.572 |
| train Tracks × held-out Looks | 81.2 % | 5.8 / 26.0 | 3.8 / 20.4 | 0.203 / 0.725 | 0.219 / 0.833 |
| held-out Tracks × held-out Looks | 74.9 % | 5.9 / 29.2 | 4.1 / 21.1 | 0.202 / 0.794 | 0.221 / 0.927 |
| Look Probe cyan_car (held-out Tracks) | 67.3 % | 5.1 / 19.2 | 3.3 / 12.5 | 0.177 / 0.590 | 0.189 / 0.634 |
| Look Probe magenta_grass (held-out Tracks) | 81.3 % | 4.9 / 18.7 | 3.8 / 13.9 | 0.206 / 0.669 | 0.225 / 0.752 |
| Look Probe white_road (held-out Tracks) | 71.4 % | 5.4 / 20.3 | 3.5 / 12.7 | 0.173 / 0.577 | 0.186 / 0.616 |
| Look Probe checker_grass (held-out Tracks) | 76.9 % | 9.7 / 67.3 | 6.9 / 70.6 | 0.312 / 1.217 | 0.376 / 1.664 |
| Look Probe dim (held-out Tracks) | 79.8 % | 5.4 / 20.6 | 3.4 / 12.8 | 0.187 / 0.588 | 0.201 / 0.648 |
| Look Probe bright (held-out Tracks) | 81.3 % | 5.0 / 19.8 | 3.6 / 13.4 | 0.181 / 0.606 | 0.192 / 0.680 |
| Look Probe wedge_nose (held-out Tracks) | 77.3 % | 6.3 / 24.9 | 3.9 / 14.0 | 0.181 / 0.558 | 0.194 / 0.614 |
| Look Probe decor (held-out Tracks) | 77.0 % | 6.6 / 52.6 | 5.2 / 35.8 | 0.249 / 1.016 | 0.284 / 1.201 |
| v1 colour Probe brown_grass (regression) | 83.0 % | 4.6 / 17.6 | 3.5 / 14.7 | 0.166 / 0.558 | 0.178 / 0.629 |
| v1 colour Probe light_road (regression) | 83.5 % | 4.3 / 15.7 | 3.3 / 12.1 | 0.167 / 0.526 | 0.177 / 0.565 |
| v1 colour Probe blue_car (regression) | 73.3 % | 4.6 / 15.9 | 3.3 / 12.1 | 0.168 / 0.571 | 0.179 / 0.617 |
| v1 colour Probe no_kerb (regression) | 83.3 % | 4.1 / 15.1 | 3.4 / 12.4 | 0.164 / 0.543 | 0.176 / 0.581 |

**val: development split, no verdict (lateral p95 2.860 (≤ 0.4) m, p99 3.751 (≤ 0.8) m, rel. heading p95 21.7 (≤ 13.0)°, p99 38.5 (≤ 24.0)°; readout version 2, thresholds version 2)**
