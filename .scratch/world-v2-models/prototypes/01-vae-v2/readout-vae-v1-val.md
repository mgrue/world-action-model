# Readout: vae-v1

Split `val`, 4096 picks per cell, Displaced Frames; MLP rows unless marked. Encoder card sha256 `ebbc8ec1cee99c12…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 1.005 / 2.197 / 2.817 | 15.6 / 33.6 / 59.5 | 74.7 % | 0.0836 / 0.2181 | 20.27 | 172.9 |
| train Tracks × training Looks | 4096 | 0.948 / 2.172 / 2.685 | 15.1 / 33.3 / 59.1 | 85.2 % | 0.0427 / 0.1495 | 12.86 | 123.7 |
| train Tracks × held-out Looks | 4096 | 0.969 / 2.139 / 2.694 | 15.1 / 33.1 / 60.5 | 78.5 % | 0.0552 / 0.1757 | 18.73 | 162.4 |
| held-out Tracks × held-out Looks | 4096 | 0.978 / 2.159 / 2.668 | 15.4 / 33.7 / 60.0 | 72.9 % | 0.0813 / 0.2153 | 22.08 | 172.8 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.990 / 2.206 / 2.788 | 15.5 / 33.6 / 58.4 | 74.9 % | 0.0837 / 0.2168 | 20.81 | 173.0 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.989 / 1.997 / 2.403 | 15.1 / 32.9 / 60.1 | 71.8 % | 0.0883 / 0.2125 | 21.73 | 173.4 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.978 / 2.092 / 2.432 | 14.9 / 31.9 / 59.6 | 72.0 % | 0.0826 / 0.2108 | 21.75 | 172.5 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.988 / 2.138 / 2.653 | 15.4 / 33.3 / 58.5 | 73.7 % | 0.0839 / 0.2140 | 20.71 | 172.5 |
| Look Probe dim (held-out Tracks) | 4096 | 1.011 / 2.348 / 2.889 | 15.1 / 35.3 / 61.4 | 71.3 % | 0.0862 / 0.2157 | 23.38 | 172.3 |
| Look Probe bright (held-out Tracks) | 4096 | 0.989 / 2.093 / 2.487 | 15.3 / 32.8 / 59.0 | 72.0 % | 0.0829 / 0.2173 | 21.12 | 172.9 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 1.007 / 2.198 / 2.790 | 15.5 / 33.7 / 59.8 | 73.3 % | 0.0832 / 0.2193 | 22.16 | 172.1 |
| Look Probe decor (held-out Tracks) | 4096 | 1.001 / 2.225 / 2.787 | 15.7 / 34.1 / 58.8 | 70.4 % | 0.0830 / 0.2186 | 22.91 | 173.2 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.990 / 2.343 / 2.906 | 15.1 / 31.8 / 57.2 | 76.5 % | 0.0824 / 0.2046 | 21.53 | 173.2 |
| v1 colour Probe light_road (regression) | 4096 | 0.982 / 2.141 / 2.647 | 15.1 / 32.9 / 59.0 | 74.7 % | 0.0842 / 0.2173 | 20.51 | 172.1 |
| v1 colour Probe blue_car (regression) | 4096 | 1.008 / 2.211 / 2.788 | 15.3 / 33.8 / 58.5 | 79.6 % | 0.0805 / 0.2148 | 15.67 | 173.6 |
| v1 colour Probe no_kerb (regression) | 4096 | 1.005 / 2.215 / 2.862 | 15.5 / 33.3 / 59.5 | 75.2 % | 0.0831 / 0.2172 | 19.86 | 172.7 |
| ridge (gate cell, reported only) | 4096 | 0.977 / 1.923 / 2.099 | 15.3 / 30.0 / 58.9 | 72.8 % | 0.0823 / 0.1789 | 19.02 | 172.4 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

**val: development split, no verdict (lateral p95 2.197 (≤ 0.25) m, p99 2.817 (≤ 0.5) m, rel. heading p95 33.6 (≤ 8.0)°, p99 59.5 (≤ 16.0)°; thresholds version 1)**
