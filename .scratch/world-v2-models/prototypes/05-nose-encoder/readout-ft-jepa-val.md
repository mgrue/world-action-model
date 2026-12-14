# Readout: 20261214-0031-ft-jepa

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `fa1b014d8430d969…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.313 / 2.095 / 3.554 | 7.0 / 24.6 / 43.4 | 94.6 % | 0.0344 / 0.1229 | 1.97 | 166.2 |
| train Tracks × training Looks | 4096 | 0.255 / 1.107 / 3.141 | 6.7 / 22.6 / 47.1 | 95.8 % | 0.0201 / 0.0838 | 1.56 | 24.4 |
| train Tracks × held-out Looks | 4096 | 0.318 / 2.156 / 3.472 | 7.9 / 29.7 / 69.8 | 93.3 % | 0.0275 / 0.1111 | 3.20 | 119.0 |
| held-out Tracks × held-out Looks | 4096 | 0.349 / 2.464 / 3.551 | 8.4 / 32.4 / 62.5 | 91.4 % | 0.0394 / 0.1386 | 4.35 | 170.0 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.330 / 2.758 / 3.579 | 7.2 / 25.5 / 44.7 | 94.2 % | 0.0389 / 0.1303 | 1.95 | 172.7 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.344 / 2.115 / 3.460 | 8.0 / 27.6 / 50.5 | 93.4 % | 0.0368 / 0.1243 | 2.13 | 165.6 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.291 / 2.416 / 3.561 | 7.5 / 25.0 / 44.4 | 94.7 % | 0.0365 / 0.1273 | 2.00 | 169.9 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.513 / 2.636 / 3.451 | 11.1 / 49.6 / 87.1 | 81.6 % | 0.0465 / 0.1639 | 6.86 | 168.6 |
| Look Probe dim (held-out Tracks) | 4096 | 0.336 / 2.303 / 3.589 | 7.4 / 25.9 / 45.1 | 94.4 % | 0.0337 / 0.1188 | 2.11 | 167.5 |
| Look Probe bright (held-out Tracks) | 4096 | 0.344 / 2.358 / 3.527 | 7.6 / 26.7 / 45.9 | 93.8 % | 0.0380 / 0.1325 | 2.40 | 168.9 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.320 / 2.808 / 3.729 | 8.6 / 30.3 / 50.6 | 94.5 % | 0.0375 / 0.1263 | 2.10 | 168.4 |
| Look Probe decor (held-out Tracks) | 4096 | 0.440 / 2.566 / 3.452 | 9.1 / 40.9 / 79.6 | 85.1 % | 0.0437 / 0.1522 | 14.07 | 167.1 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.299 / 2.189 / 3.511 | 7.0 / 24.2 / 45.1 | 94.9 % | 0.0337 / 0.1174 | 2.16 | 167.7 |
| v1 colour Probe light_road (regression) | 4096 | 0.281 / 1.710 / 3.477 | 6.7 / 23.5 / 41.8 | 94.5 % | 0.0327 / 0.1203 | 1.92 | 163.4 |
| v1 colour Probe blue_car (regression) | 4096 | 0.306 / 2.261 / 3.505 | 6.9 / 23.8 / 44.2 | 94.2 % | 0.0350 / 0.1234 | 1.95 | 168.2 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.290 / 1.850 / 3.496 | 6.8 / 24.4 / 44.1 | 94.5 % | 0.0324 / 0.1187 | 1.69 | 166.8 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 0.851 / 2.329 / 2.999 | 10.5 / 32.3 / 50.7 | 94.6 % | 0.0344 / 0.1229 | 1.97 | 166.2 |
| ridge (gate cell, reported only) | 4096 | 0.962 / 1.923 / 2.153 | 14.0 / 30.9 / 58.4 | 83.9 % | 0.0507 / 0.1609 | 4.44 | 147.3 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 91.2 % | 4.6 / 17.2 | 4.5 / 17.0 | 0.254 / 0.812 | 0.285 / 0.919 |
| train Tracks × training Looks | 95.6 % | 4.5 / 15.6 | 4.2 / 15.8 | 0.224 / 0.718 | 0.244 / 0.804 |
| train Tracks × held-out Looks | 90.9 % | 5.4 / 21.8 | 4.9 / 24.0 | 0.259 / 0.895 | 0.295 / 1.072 |
| held-out Tracks × held-out Looks | 86.7 % | 5.6 / 23.9 | 5.2 / 27.3 | 0.274 / 0.942 | 0.311 / 1.196 |
| Look Probe cyan_car (held-out Tracks) | 84.4 % | 5.0 / 17.7 | 4.6 / 17.7 | 0.248 / 0.816 | 0.278 / 0.947 |
| Look Probe magenta_grass (held-out Tracks) | 89.3 % | 5.0 / 18.8 | 5.3 / 20.2 | 0.276 / 0.937 | 0.315 / 1.087 |
| Look Probe white_road (held-out Tracks) | 87.3 % | 5.8 / 20.7 | 4.1 / 15.7 | 0.230 / 0.755 | 0.251 / 0.845 |
| Look Probe checker_grass (held-out Tracks) | 85.1 % | 6.8 / 38.4 | 8.6 / 58.3 | 0.359 / 1.202 | 0.441 / 1.738 |
| Look Probe dim (held-out Tracks) | 89.6 % | 5.1 / 18.6 | 4.7 / 18.3 | 0.264 / 0.884 | 0.296 / 1.003 |
| Look Probe bright (held-out Tracks) | 89.3 % | 5.1 / 19.6 | 4.8 / 19.0 | 0.272 / 0.876 | 0.308 / 1.017 |
| Look Probe wedge_nose (held-out Tracks) | 87.6 % | 6.8 / 24.3 | 5.0 / 19.1 | 0.257 / 0.853 | 0.285 / 0.959 |
| Look Probe decor (held-out Tracks) | 83.4 % | 6.2 / 48.0 | 6.6 / 50.5 | 0.326 / 1.127 | 0.383 / 1.636 |
| v1 colour Probe brown_grass (regression) | 90.6 % | 4.9 / 16.9 | 4.5 / 16.5 | 0.242 / 0.804 | 0.266 / 0.876 |
| v1 colour Probe light_road (regression) | 92.2 % | 4.3 / 15.5 | 4.4 / 16.5 | 0.234 / 0.760 | 0.257 / 0.846 |
| v1 colour Probe blue_car (regression) | 90.2 % | 4.4 / 16.0 | 4.6 / 17.2 | 0.247 / 0.813 | 0.274 / 0.962 |
| v1 colour Probe no_kerb (regression) | 92.5 % | 4.3 / 15.3 | 4.5 / 17.1 | 0.240 / 0.784 | 0.267 / 0.875 |

**val: development split, no verdict (lateral p95 2.095 (≤ 0.4) m, p99 3.554 (≤ 0.8) m, rel. heading p95 24.6 (≤ 13.0)°, p99 43.4 (≤ 24.0)°; readout version 2, thresholds version 2)**
