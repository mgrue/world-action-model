# Readout: 20261214-0823-ft-fwd20

Split `val`, 4096 picks per cell, Displaced Frames. Readout version 2: lateral and relative heading from the decomposed joint conv head (131072 Frames, 8000 steps); branch, curvature and absolute pose from the version 1 flat MLPs (65536 Frames). Encoder card sha256 `62e04d03a611a6dc…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 0.238 / 2.423 / 3.582 | 7.1 / 24.7 / 44.6 | 92.2 % | 0.0555 / 0.1548 | 3.35 | 168.1 |
| train Tracks × training Looks | 4096 | 0.204 / 1.093 / 3.385 | 6.7 / 22.7 / 44.3 | 95.5 % | 0.0214 / 0.0890 | 2.18 | 45.4 |
| train Tracks × held-out Looks | 4096 | 0.261 / 2.566 / 3.656 | 7.9 / 30.3 / 68.8 | 91.5 % | 0.0343 / 0.1247 | 5.74 | 125.0 |
| held-out Tracks × held-out Looks | 4096 | 0.302 / 2.774 / 3.679 | 8.4 / 33.2 / 72.2 | 89.0 % | 0.0609 / 0.1611 | 7.11 | 170.7 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 0.276 / 2.952 / 3.659 | 7.6 / 25.8 / 46.8 | 92.2 % | 0.0595 / 0.1552 | 3.34 | 170.6 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 0.265 / 2.376 / 3.497 | 7.9 / 27.4 / 55.2 | 90.2 % | 0.0579 / 0.1585 | 3.97 | 168.4 |
| Look Probe white_road (held-out Tracks) | 4096 | 0.262 / 3.043 / 3.766 | 7.9 / 28.2 / 47.2 | 91.4 % | 0.0666 / 0.1636 | 5.69 | 172.7 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 0.418 / 2.634 / 3.491 | 11.8 / 56.7 / 96.3 | 75.7 % | 0.0669 / 0.1807 | 12.29 | 170.6 |
| Look Probe dim (held-out Tracks) | 4096 | 0.280 / 2.739 / 3.698 | 7.8 / 26.7 / 54.1 | 91.2 % | 0.0582 / 0.1577 | 4.37 | 169.1 |
| Look Probe bright (held-out Tracks) | 4096 | 0.264 / 2.677 / 3.588 | 7.6 / 27.5 / 48.9 | 91.0 % | 0.0600 / 0.1607 | 4.73 | 170.9 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 0.259 / 2.808 / 3.688 | 8.7 / 29.7 / 53.6 | 92.5 % | 0.0580 / 0.1577 | 3.41 | 169.7 |
| Look Probe decor (held-out Tracks) | 4096 | 0.340 / 2.513 / 3.430 | 8.6 / 35.5 / 77.0 | 84.6 % | 0.0608 / 0.1733 | 11.47 | 168.8 |
| v1 colour Probe brown_grass (regression) | 4096 | 0.212 / 2.388 / 3.577 | 6.7 / 24.0 / 52.9 | 92.6 % | 0.0522 / 0.1454 | 4.08 | 165.9 |
| v1 colour Probe light_road (regression) | 4096 | 0.227 / 2.192 / 3.602 | 6.8 / 23.5 / 43.9 | 92.6 % | 0.0549 / 0.1499 | 3.18 | 168.7 |
| v1 colour Probe blue_car (regression) | 4096 | 0.237 / 2.783 / 3.605 | 6.9 / 23.9 / 44.9 | 92.2 % | 0.0543 / 0.1535 | 3.40 | 168.8 |
| v1 colour Probe no_kerb (regression) | 4096 | 0.223 / 2.156 / 3.497 | 6.7 / 22.6 / 42.2 | 92.2 % | 0.0530 / 0.1525 | 2.82 | 165.6 |
| readout version 1 (flat MLP, gate cell, reported only) | 4096 | 0.975 / 2.467 / 3.187 | 15.4 / 37.8 / 58.4 | 92.2 % | 0.0555 / 0.1548 | 3.35 | 168.1 |
| ridge (gate cell, reported only) | 4096 | 0.972 / 1.929 / 2.110 | 15.2 / 30.0 / 58.2 | 81.1 % | 0.0830 / 0.1785 | 7.79 | 165.0 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

Gate-head parts (reported):

| cell | nose acc. | car axis p50 / p95 (°) | road axis p50 / p95 (°) | \|offset\| err. p50 / p95 (m) | lateral, true direction p50 / p95 (m) |
|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 88.4 % | 5.1 / 20.4 | 4.3 / 16.4 | 0.193 / 0.640 | 0.206 / 0.677 |
| train Tracks × training Looks | 94.2 % | 4.8 / 17.3 | 3.9 / 15.2 | 0.178 / 0.566 | 0.191 / 0.621 |
| train Tracks × held-out Looks | 86.4 % | 6.2 / 28.8 | 4.6 / 23.8 | 0.204 / 0.752 | 0.223 / 0.859 |
| held-out Tracks × held-out Looks | 81.2 % | 6.6 / 33.3 | 5.0 / 31.6 | 0.216 / 0.836 | 0.239 / 0.960 |
| Look Probe cyan_car (held-out Tracks) | 79.0 % | 5.8 / 22.9 | 4.2 / 16.4 | 0.199 / 0.658 | 0.215 / 0.712 |
| Look Probe magenta_grass (held-out Tracks) | 87.9 % | 5.6 / 21.8 | 5.1 / 19.6 | 0.216 / 0.752 | 0.236 / 0.834 |
| Look Probe white_road (held-out Tracks) | 75.4 % | 6.7 / 24.1 | 4.0 / 15.9 | 0.177 / 0.651 | 0.194 / 0.700 |
| Look Probe checker_grass (held-out Tracks) | 78.4 % | 10.5 / 72.6 | 9.2 / 72.0 | 0.294 / 1.247 | 0.347 / 1.632 |
| Look Probe dim (held-out Tracks) | 84.5 % | 6.1 / 23.8 | 4.6 / 18.1 | 0.219 / 0.717 | 0.238 / 0.788 |
| Look Probe bright (held-out Tracks) | 84.8 % | 5.7 / 24.3 | 4.5 / 17.8 | 0.206 / 0.680 | 0.223 / 0.747 |
| Look Probe wedge_nose (held-out Tracks) | 84.9 % | 7.2 / 27.9 | 4.6 / 17.2 | 0.202 / 0.647 | 0.218 / 0.711 |
| Look Probe decor (held-out Tracks) | 83.7 % | 6.6 / 51.7 | 6.1 / 41.6 | 0.257 / 1.009 | 0.289 / 1.221 |
| v1 colour Probe brown_grass (regression) | 89.2 % | 4.9 / 18.9 | 4.2 / 16.3 | 0.179 / 0.593 | 0.191 / 0.640 |
| v1 colour Probe light_road (regression) | 89.2 % | 5.0 / 18.5 | 4.2 / 16.4 | 0.188 / 0.611 | 0.200 / 0.656 |
| v1 colour Probe blue_car (regression) | 85.5 % | 5.0 / 18.7 | 4.3 / 16.0 | 0.189 / 0.624 | 0.205 / 0.685 |
| v1 colour Probe no_kerb (regression) | 90.2 % | 4.5 / 17.9 | 4.2 / 16.0 | 0.186 / 0.619 | 0.199 / 0.658 |

**val: development split, no verdict (lateral p95 2.423 (≤ 0.4) m, p99 3.582 (≤ 0.8) m, rel. heading p95 24.7 (≤ 13.0)°, p99 44.6 (≤ 24.0)°; readout version 2, thresholds version 2)**
