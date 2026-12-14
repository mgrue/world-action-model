# Readout: 20261214-1213-sup16

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `0329c6ff1aa44d23…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.065 / 0.222 / 0.503 | 2.4 / 8.3 / 15.6 | 97.3 % | 0.0154 / 0.0593 | 0.79 | 7.4 |
| train Tracks × training Looks | 4096 | 0.062 / 0.212 / 0.450 | 2.3 / 8.5 / 20.5 | 97.8 % | 0.0134 / 0.0540 | 0.73 | 6.9 |
| train Tracks × held-out Looks | 4096 | 0.077 / 0.368 / 1.465 | 2.9 / 13.3 / 67.2 | 96.1 % | 0.0164 / 0.0719 | 2.37 | 13.0 |
| held-out Tracks × held-out Looks | 4096 | 0.084 / 0.509 / 1.830 | 2.9 / 15.2 / 65.2 | 95.0 % | 0.0188 / 0.0777 | 3.01 | 14.3 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.068 / 0.239 / 0.783 | 2.4 / 8.6 / 17.2 | 97.4 % | 0.0164 / 0.0629 | 0.81 | 8.6 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.070 / 0.232 / 0.564 | 2.5 / 9.0 / 18.0 | 97.2 % | 0.0160 / 0.0592 | 0.84 | 8.1 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.063 / 0.213 / 0.643 | 2.3 / 8.4 / 17.4 | 97.1 % | 0.0160 / 0.0617 | 0.79 | 8.5 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.151 / 1.626 / 2.698 | 5.1 / 67.2 / 92.2 | 86.9 % | 0.0280 / 0.1287 | 6.10 | 55.7 |
| Look Probe dim (held-out Tracks) | 4096 | 0.072 / 0.246 / 0.607 | 2.5 / 8.9 / 18.6 | 97.2 % | 0.0164 / 0.0614 | 0.85 | 8.8 |
| Look Probe bright (held-out Tracks) | 4096 | 0.071 / 0.246 / 0.622 | 2.5 / 9.6 / 20.4 | 97.2 % | 0.0161 / 0.0626 | 0.86 | 9.2 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.098 / 0.326 / 0.761 | 4.3 / 15.0 / 26.9 | 97.1 % | 0.0174 / 0.0691 | 1.17 | 16.7 |
| Look Probe decor (held-out Tracks) | 4096 | 0.104 / 0.597 / 1.640 | 2.9 / 13.7 / 43.9 | 93.6 % | 0.0240 / 0.0915 | 6.32 | 25.3 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.065 / 0.227 / 0.689 | 2.4 / 8.5 / 23.4 | 97.3 % | 0.0155 / 0.0611 | 0.87 | 7.8 |
| v1 colour Probe light_road (regression) | 4096 | 0.064 / 0.219 / 0.449 | 2.3 / 8.3 / 15.8 | 97.2 % | 0.0154 / 0.0566 | 0.77 | 7.4 |
| v1 colour Probe blue_car (regression) | 4096 | 0.067 / 0.238 / 0.708 | 2.4 / 8.6 / 17.7 | 97.3 % | 0.0158 / 0.0602 | 0.78 | 8.4 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.063 / 0.221 / 0.467 | 2.3 / 8.1 / 16.7 | 97.2 % | 0.0153 / 0.0579 | 0.78 | 7.0 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 0.122 / 0.567 / 1.199 | 3.4 / 13.2 / 28.8 | 97.3 % | 0.0154 / 0.0593 | 0.79 | 7.4 |
| ridge (gate cell, reported only) | 4096 | 0.956 / 1.910 / 2.114 | 12.4 / 29.2 / 56.7 | 86.2 % | 0.0627 / 0.1534 | 3.51 | 110.4 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 99.8 % | 1.6 / 4.9 | 1.7 / 6.7 | 0.063 / 0.214 | 0.065 / 0.220 |
| train Tracks × training Looks | 99.9 % | 1.5 / 4.9 | 1.7 / 6.8 | 0.061 / 0.203 | 0.062 / 0.210 |
| train Tracks × held-out Looks | 99.5 % | 1.8 / 7.2 | 2.1 / 10.8 | 0.074 / 0.321 | 0.077 / 0.341 |
| held-out Tracks × held-out Looks | 99.4 % | 1.9 / 7.5 | 2.1 / 13.9 | 0.081 / 0.396 | 0.083 / 0.476 |
| Look Probe cyan_car (held-out Tracks) | 99.2 % | 1.6 / 5.2 | 1.7 / 6.9 | 0.065 / 0.220 | 0.066 / 0.229 |
| Look Probe magenta_grass (held-out Tracks) | 99.9 % | 1.6 / 5.5 | 1.7 / 7.2 | 0.068 / 0.222 | 0.070 / 0.229 |
| Look Probe white_road (held-out Tracks) | 99.4 % | 1.6 / 5.2 | 1.6 / 6.8 | 0.061 / 0.200 | 0.063 / 0.205 |
| Look Probe checker_grass (held-out Tracks) | 97.9 % | 2.4 / 11.4 | 4.3 / 69.3 | 0.138 / 0.988 | 0.150 / 1.476 |
| Look Probe dim (held-out Tracks) | 99.6 % | 1.6 / 5.6 | 1.8 / 7.1 | 0.070 / 0.235 | 0.071 / 0.244 |
| Look Probe bright (held-out Tracks) | 99.5 % | 1.7 / 5.8 | 1.7 / 7.4 | 0.068 / 0.235 | 0.070 / 0.240 |
| Look Probe wedge_nose (held-out Tracks) | 99.6 % | 3.2 / 11.2 | 2.7 / 9.4 | 0.094 / 0.309 | 0.097 / 0.313 |
| Look Probe decor (held-out Tracks) | 99.3 % | 1.9 / 8.6 | 2.3 / 12.2 | 0.098 / 0.546 | 0.105 / 0.572 |
| v1 colour Probe brown_grass (regression) | 99.9 % | 1.5 / 4.9 | 1.7 / 7.1 | 0.064 / 0.215 | 0.065 / 0.224 |
| v1 colour Probe light_road (regression) | 99.8 % | 1.5 / 4.8 | 1.6 / 6.6 | 0.062 / 0.212 | 0.064 / 0.218 |
| v1 colour Probe blue_car (regression) | 99.2 % | 1.5 / 5.0 | 1.7 / 6.9 | 0.065 / 0.218 | 0.066 / 0.227 |
| v1 colour Probe no_kerb (regression) | 99.8 % | 1.4 / 4.5 | 1.7 / 6.7 | 0.061 / 0.210 | 0.063 / 0.217 |

**val: development split, no verdict (lateral p95 0.222 (≤ 0.4) m, p99 0.503 (≤ 0.8) m, rel. heading p95 8.3 (≤ 13.0)°, p99 15.6 (≤ 24.0)°; readout version 2, thresholds version 2)**
