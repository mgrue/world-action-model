# Readout: vae-v1

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `ebbc8ec1cee99c12…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.702 / 3.149 / 3.647 | 15.0 / 30.9 / 57.0 | 74.7 % | 0.0836 / 0.2181 | 20.27 | 172.9 |
| train Tracks × training Looks | 4096 | 0.442 / 2.834 / 3.480 | 14.8 / 30.5 / 60.2 | 85.2 % | 0.0427 / 0.1495 | 12.86 | 123.7 |
| train Tracks × held-out Looks | 4096 | 0.594 / 2.978 / 3.527 | 15.0 / 31.1 / 60.7 | 78.5 % | 0.0552 / 0.1757 | 18.73 | 162.4 |
| held-out Tracks × held-out Looks | 4096 | 0.775 / 3.121 / 3.598 | 15.1 / 30.9 / 57.9 | 72.9 % | 0.0813 / 0.2153 | 22.08 | 172.8 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.809 / 3.169 / 3.641 | 15.1 / 31.3 / 60.9 | 74.9 % | 0.0837 / 0.2168 | 20.81 | 173.0 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.770 / 3.066 / 3.557 | 15.0 / 30.9 / 60.2 | 71.8 % | 0.0883 / 0.2125 | 21.73 | 173.4 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.704 / 3.137 / 3.652 | 14.9 / 31.0 / 60.4 | 72.0 % | 0.0826 / 0.2108 | 21.75 | 172.5 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.724 / 3.133 / 3.594 | 15.2 / 30.7 / 59.2 | 73.7 % | 0.0839 / 0.2140 | 20.71 | 172.5 |
| Look Probe dim (held-out Tracks) | 4096 | 0.871 / 3.006 / 3.611 | 15.0 / 30.9 / 57.4 | 71.3 % | 0.0862 / 0.2157 | 23.38 | 172.3 |
| Look Probe bright (held-out Tracks) | 4096 | 0.736 / 3.119 / 3.580 | 15.2 / 30.7 / 59.3 | 72.0 % | 0.0829 / 0.2173 | 21.12 | 172.9 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.779 / 3.141 / 3.621 | 15.0 / 30.9 / 57.7 | 73.3 % | 0.0832 / 0.2193 | 22.16 | 172.1 |
| Look Probe decor (held-out Tracks) | 4096 | 0.813 / 3.020 / 3.530 | 15.1 / 31.5 / 58.4 | 70.4 % | 0.0830 / 0.2186 | 22.91 | 173.2 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.720 / 3.224 / 3.708 | 15.2 / 30.8 / 58.1 | 76.5 % | 0.0824 / 0.2046 | 21.53 | 173.2 |
| v1 colour Probe light_road (regression) | 4096 | 0.712 / 3.214 / 3.662 | 15.0 / 30.6 / 57.9 | 74.7 % | 0.0842 / 0.2173 | 20.51 | 172.1 |
| v1 colour Probe blue_car (regression) | 4096 | 0.743 / 3.175 / 3.652 | 14.9 / 31.3 / 59.2 | 79.6 % | 0.0805 / 0.2148 | 15.67 | 173.6 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.719 / 3.182 / 3.684 | 15.0 / 30.9 / 58.2 | 75.2 % | 0.0831 / 0.2172 | 19.86 | 172.7 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 1.005 / 2.197 / 2.817 | 15.6 / 33.6 / 59.5 | 74.7 % | 0.0836 / 0.2181 | 20.27 | 172.9 |
| ridge (gate cell, reported only) | 4096 | 0.977 / 1.923 / 2.099 | 15.3 / 30.0 / 58.9 | 72.8 % | 0.0823 / 0.1789 | 19.02 | 172.4 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 54.9 % | 15.8 / 45.0 | 7.3 / 33.1 | 0.335 / 1.132 | 0.399 / 1.436 |
| train Tracks × training Looks | 75.9 % | 14.5 / 38.5 | 6.2 / 25.0 | 0.310 / 1.056 | 0.350 / 1.233 |
| train Tracks × held-out Looks | 64.5 % | 16.0 / 50.0 | 7.3 / 43.6 | 0.349 / 1.167 | 0.409 / 1.471 |
| held-out Tracks × held-out Looks | 51.3 % | 16.9 / 53.9 | 8.2 / 46.8 | 0.353 / 1.218 | 0.429 / 1.615 |
| Look Probe cyan_car (held-out Tracks) | 48.1 % | 16.3 / 46.6 | 7.4 / 33.6 | 0.354 / 1.187 | 0.424 / 1.484 |
| Look Probe magenta_grass (held-out Tracks) | 52.5 % | 16.1 / 51.7 | 8.4 / 42.5 | 0.379 / 1.209 | 0.452 / 1.577 |
| Look Probe white_road (held-out Tracks) | 51.7 % | 15.8 / 43.1 | 6.0 / 27.1 | 0.313 / 1.162 | 0.357 / 1.444 |
| Look Probe checker_grass (held-out Tracks) | 54.8 % | 16.3 / 46.5 | 7.5 / 35.8 | 0.347 / 1.161 | 0.416 / 1.508 |
| Look Probe dim (held-out Tracks) | 51.5 % | 17.8 / 60.9 | 9.9 / 60.2 | 0.399 / 1.298 | 0.523 / 1.801 |
| Look Probe bright (held-out Tracks) | 53.8 % | 16.1 / 48.4 | 7.5 / 37.7 | 0.356 / 1.154 | 0.427 / 1.511 |
| Look Probe wedge_nose (held-out Tracks) | 52.8 % | 16.9 / 51.5 | 8.1 / 41.5 | 0.362 / 1.202 | 0.445 / 1.582 |
| Look Probe decor (held-out Tracks) | 53.3 % | 18.2 / 65.1 | 9.8 / 64.8 | 0.380 / 1.278 | 0.493 / 1.814 |
| v1 colour Probe brown_grass (regression) | 53.1 % | 15.9 / 42.8 | 6.9 / 29.2 | 0.334 / 1.081 | 0.385 / 1.272 |
| v1 colour Probe light_road (regression) | 51.8 % | 15.9 / 42.9 | 7.0 / 29.5 | 0.330 / 1.100 | 0.381 / 1.341 |
| v1 colour Probe blue_car (regression) | 51.1 % | 15.8 / 42.0 | 6.9 / 27.5 | 0.335 / 1.117 | 0.374 / 1.312 |
| v1 colour Probe no_kerb (regression) | 53.9 % | 15.9 / 44.1 | 7.2 / 31.4 | 0.333 / 1.108 | 0.393 / 1.387 |

**val: development split, no verdict (lateral p95 3.149 (≤ 0.25) m, p99 3.647 (≤ 0.5) m, rel. heading p95 30.9 (≤ 8.0)°, p99 57.0 (≤ 16.0)°; readout version 2, thresholds version 1)**
