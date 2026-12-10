# Readout: 20261210-1018-vae-v2

Split `val`, 4096 picks per cell, Displaced Frames; MLP rows unless marked. Encoder card sha256 `9c4b034c0ae493ee…`.

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| held-out Tracks × training Looks (GATE) | 4096 | 1.033 / 2.569 / 3.167 | 15.3 / 37.6 / 56.6 | 92.4 % | 0.0711 / 0.1758 | 3.66 | 175.2 |
| train Tracks × training Looks | 4096 | 0.867 / 2.330 / 3.013 | 14.8 / 37.3 / 59.8 | 95.1 % | 0.0241 / 0.0967 | 2.51 | 61.7 |
| train Tracks × held-out Looks | 4096 | 0.924 / 2.440 / 3.235 | 15.0 / 37.1 / 60.0 | 91.7 % | 0.0368 / 0.1402 | 6.40 | 152.4 |
| held-out Tracks × held-out Looks | 4096 | 1.013 / 2.535 / 3.195 | 15.1 / 37.2 / 60.6 | 89.1 % | 0.0720 / 0.1852 | 7.46 | 174.4 |
| Look Probe cyan_car (held-out Tracks) | 4096 | 1.026 / 2.570 / 3.176 | 15.2 / 36.9 / 58.5 | 92.8 % | 0.0712 / 0.1760 | 3.66 | 175.5 |
| Look Probe magenta_grass (held-out Tracks) | 4096 | 1.008 / 2.399 / 3.021 | 15.2 / 36.2 / 58.0 | 90.7 % | 0.0723 / 0.1807 | 3.91 | 175.0 |
| Look Probe white_road (held-out Tracks) | 4096 | 1.040 / 2.606 / 3.320 | 15.3 / 35.3 / 59.2 | 90.8 % | 0.0712 / 0.1775 | 5.79 | 175.1 |
| Look Probe checker_grass (held-out Tracks) | 4096 | 1.030 / 2.556 / 3.166 | 15.7 / 38.9 / 62.7 | 82.8 % | 0.0782 / 0.1903 | 10.77 | 174.4 |
| Look Probe dim (held-out Tracks) | 4096 | 1.022 / 2.500 / 3.098 | 15.4 / 38.0 / 58.2 | 91.5 % | 0.0715 / 0.1831 | 3.67 | 174.9 |
| Look Probe bright (held-out Tracks) | 4096 | 1.008 / 2.513 / 3.061 | 15.1 / 35.5 / 56.6 | 91.2 % | 0.0734 / 0.1781 | 5.38 | 175.3 |
| Look Probe wedge_nose (held-out Tracks) | 4096 | 1.021 / 2.546 / 3.158 | 15.4 / 37.6 / 58.5 | 91.7 % | 0.0707 / 0.1770 | 4.06 | 175.1 |
| Look Probe decor (held-out Tracks) | 4096 | 1.053 / 2.666 / 3.450 | 15.6 / 38.9 / 58.4 | 82.3 % | 0.0744 / 0.1847 | 13.26 | 174.7 |
| v1 colour Probe brown_grass (regression) | 4096 | 1.058 / 2.643 / 3.355 | 15.0 / 38.5 / 58.1 | 92.3 % | 0.0709 / 0.1745 | 4.29 | 174.3 |
| v1 colour Probe light_road (regression) | 4096 | 1.026 / 2.570 / 3.258 | 15.0 / 37.1 / 55.5 | 92.7 % | 0.0707 / 0.1739 | 3.29 | 175.1 |
| v1 colour Probe blue_car (regression) | 4096 | 1.024 / 2.559 / 3.249 | 15.2 / 36.4 / 57.1 | 92.7 % | 0.0708 / 0.1759 | 3.39 | 175.6 |
| v1 colour Probe no_kerb (regression) | 4096 | 1.027 / 2.538 / 3.136 | 15.2 / 37.6 / 61.6 | 92.8 % | 0.0692 / 0.1758 | 3.06 | 175.4 |
| ridge (gate cell, reported only) | 4096 | 0.977 / 1.919 / 2.104 | 15.2 / 29.9 / 58.7 | 79.9 % | 0.0829 / 0.1778 | 9.67 | 171.9 |
| predict-0 / majority class (gate cell) | 4096 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | 72.5 % | 0.0839 / 0.1755 | — | — |

**val: development split, no verdict (lateral p95 2.569 (≤ 0.25) m, p99 3.167 (≤ 0.5) m, rel. heading p95 37.6 (≤ 8.0)°, p99 56.6 (≤ 16.0)°; thresholds version 1)**
