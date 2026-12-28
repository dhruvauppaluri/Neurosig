# Synthetic sessions against validation mice

Command: `python -m simfactory.calibrate.realism`. 540 good units from 6 validation insertions, one per mouse.

This table has been looked at before each new prior set: v1.2 followed a look at v1.1, and v2.0 a look at v1.2. All
fitted values come from calibration mice, but which gaps to work on was chosen with this table in view, so it is no
longer an unseen test. The locked mice are; see final_check.md once it exists.

Distance is the Wasserstein distance divided by the interquartile range of the held-out units, so 0 is identical
and 1 is a shift of one interquartile range. The floor column compares calibration mice with the held-out mice
and is what a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,
and their medians are shown back-transformed. The verdict is for `ibl_v2`.

## Per-unit statistics

| statistic | held-out median | placeholder median | ibl_v1 median | ibl_v2 median | placeholder distance | ibl_v1 distance | ibl_v2 distance | other-mice floor | verdict |
|---|---|---|---|---|---|---|---|---|---|
| firing rate (Hz) | 2.34 | 3.73 | 3.34 | 2.78 | 0.391 | 0.307 | 0.121 | 0.0954 | within mouse-to-mouse range |
| ISI CV | 1.5 | 1.07 | 1.26 | 1.28 | 0.781 | 0.424 | 0.34 | 0.15 | mismatch |
| local variation | 1.01 | 0.991 | 0.944 | 0.925 | 0.416 | 0.408 | 0.187 | 0.0725 | close |
| ISIs below 10 ms (fraction) | 0.0253 | 0.0468 | 0.0389 | 0.0196 | 0.295 | 0.137 | 0.141 | 0.309 | within mouse-to-mouse range |
| 0.1th percentile ISI (ms) | 3.02 | 2.34 | 3.23 | 2.77 | 0.716 | 0.549 | 0.318 | 0.105 | mismatch |
| Fano factor, 100 ms | 1.31 | 1.04 | 1.11 | 1.1 | 0.519 | 0.262 | 0.262 | 0.144 | close |
| Fano factor, 1 s | 2.5 | 1.31 | 2.13 | 2.17 | 0.556 | 0.118 | 0.16 | 0.119 | within mouse-to-mouse range |
| correlation with PC1 | -0.0185 | 0.00518 | 0.0145 | 0.00479 | 0.17 | 0.154 | 0.134 | 0.276 | within mouse-to-mouse range |
| correlation with own region | 0.0598 | 0.00414 | 0.0626 | 0.055 | 0.568 | 0.152 | 0.0606 | 0.185 | within mouse-to-mouse range |
| wheel-speed coefficient | 0.0149 | 0.0265 | 0.0328 | 0.0097 | 0.532 | 0.195 | 0.21 | 0.357 | within mouse-to-mouse range |
| contralateral-stimulus coefficient | 1.96e-05 | 0.00399 | 0.00716 | 0.00255 | 0.547 | 0.293 | 0.187 | 0.276 | within mouse-to-mouse range |
| choice coefficient | 0 | 0.00058 | -0.00132 | 0.00157 | 0.33 | 0.315 | 0.302 | 0.291 | within mouse-to-mouse range |
| trough amplitude (uV) | 98.2 | 91.5 | 121 | 112 | 0.0922 | 0.388 | 0.285 | 0.216 | within mouse-to-mouse range |
| trough sigma (ms) | 0.0791 | 0.135 | 0.0701 | 0.0792 | 1.87 | 0.484 | 0.206 | 0.283 | within mouse-to-mouse range |
| trough-to-peak (ms) | 0.567 | 0.567 | 0.433 | 0.467 | 0.217 | 0.564 | 0.454 | 0.36 | within mouse-to-mouse range |
| repolarisation ratio | 0.334 | 0.402 | 0.343 | 0.338 | 0.462 | 0.289 | 0.273 | 0.147 | close |
| footprint length, exponential fit (um) | 20.2 | 129 | 19.9 | 19.6 | 5.1 | 0.209 | 0.227 | 0.175 | within mouse-to-mouse range |
| exponential footprint residual | 0.0945 | 0.0429 | 0.0162 | 0.112 | 1.07 | 1.57 | 0.306 | 0.43 | within mouse-to-mouse range |

## Spread over units

10th / 50th / 90th percentile.

| statistic | held-out mice | calibration mice | placeholder | ibl_v1 | ibl_v2 |
|---|---|---|---|---|---|
| firing rate (Hz) | 0.0797 / 2.27 / 11 | 0.087 / 2.47 / 15.9 | 0.703 / 3.73 / 22.9 | 0.668 / 3.34 / 15.3 | 0.107 / 2.79 / 16.6 |
| ISI CV | 0.981 / 1.5 / 2.45 | 0.865 / 1.4 / 2.55 | 0.967 / 1.07 / 1.24 | 1.04 / 1.26 / 1.74 | 0.89 / 1.28 / 1.97 |
| local variation | 0.573 / 1.01 / 1.42 | 0.523 / 0.994 / 1.47 | 0.869 / 0.991 / 1.1 | 0.793 / 0.944 / 1.07 | 0.551 / 0.925 / 1.27 |
| ISIs below 10 ms (fraction) | 0 / 0.0253 / 0.193 | 0 / 0.0367 / 0.27 | 0.00723 / 0.0468 / 0.234 | 0.00612 / 0.0389 / 0.186 | 0 / 0.0196 / 0.235 |
| 0.1th percentile ISI (ms) | 1.32 / 3.02 / 8.4 | 1.35 / 2.9 / 8.11 | 2.15 / 2.34 / 2.73 | 2.27 / 3.23 / 3.71 | 2.2 / 2.77 / 7.38 |
| Fano factor, 100 ms | 0.919 / 1.31 / 2.29 | 0.867 / 1.25 / 2.65 | 0.97 / 1.04 / 1.27 | 0.992 / 1.11 / 1.97 | 0.851 / 1.1 / 2.56 |
| Fano factor, 1 s | 1.08 / 2.5 / 6.16 | 0.993 / 2.26 / 7.03 | 0.991 / 1.31 / 3 | 1.12 / 2.13 / 7.22 | 1.03 / 2.17 / 8.69 |
| correlation with PC1 | -0.328 / -0.0185 / 0.249 | -0.276 / 0.0265 / 0.38 | -0.21 / 0.00518 / 0.224 | -0.325 / 0.0145 / 0.358 | -0.368 / 0.00479 / 0.328 |
| correlation with own region | -0.0241 / 0.0598 / 0.241 | -0.0367 / 0.0912 / 0.281 | -0.0496 / 0.00414 / 0.0668 | -0.0147 / 0.0626 / 0.199 | -0.0476 / 0.055 / 0.265 |
| wheel-speed coefficient | -0.263 / 0.0149 / 0.619 | -0.353 / 0.0217 / 0.93 | -0.0823 / 0.0265 / 0.225 | -0.295 / 0.0328 / 0.809 | -0.315 / 0.0097 / 0.84 |
| contralateral-stimulus coefficient | -0.112 / 1.96e-05 / 0.267 | -0.128 / -0.000186 / 0.197 | -0.058 / 0.00399 / 0.0787 | -0.0954 / 0.00716 / 0.149 | -0.119 / 0.00255 / 0.203 |
| choice coefficient | -0.0713 / 0 / 0.126 | -0.0983 / -2.19e-05 / 0.094 | -0.0694 / 0.00058 / 0.0681 | -0.0931 / -0.00132 / 0.0816 | -0.0937 / 0.00157 / 0.0754 |
| trough amplitude (uV) | 51.2 / 98.2 / 173 | 47.8 / 106 / 224 | 51.2 / 91.5 / 162 | 60.6 / 121 / 252 | 52.8 / 112 / 254 |
| trough sigma (ms) | 0.055 / 0.0791 / 0.11 | 0.045 / 0.0734 / 0.105 | 0.0708 / 0.135 / 0.177 | 0.0417 / 0.0701 / 0.0965 | 0.0462 / 0.0792 / 0.113 |
| trough-to-peak (ms) | 0.297 / 0.567 / 0.7 | 0.2 / 0.5 / 0.7 | 0.267 / 0.567 / 0.7 | 0.2 / 0.433 / 0.667 | 0.2 / 0.467 / 0.7 |
| repolarisation ratio | 0.212 / 0.334 / 0.522 | 0.199 / 0.326 / 0.558 | 0.241 / 0.402 / 0.669 | 0.154 / 0.343 / 0.612 | 0.152 / 0.338 / 0.606 |
| footprint length, exponential fit (um) | 12.9 / 20.2 / 27.7 | 11.6 / 19.7 / 30.1 | 99.4 / 129 / 175 | 11.3 / 19.9 / 28.5 | 9.49 / 19.6 / 29.3 |
| exponential footprint residual | 0.0548 / 0.0945 / 0.187 | 0.0642 / 0.114 / 0.233 | 0.0274 / 0.0429 / 0.0708 | 0.00651 / 0.0162 / 0.0269 | 0.0512 / 0.112 / 0.217 |

## Per-session statistics

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | placeholder | ibl_v1 | ibl_v2 |
|---|---|---|---|---|---|
| PC1 variance fraction | 0.0641 [0.038, 0.0935] | 0.0804 [0.0514, 0.123] | 0.0392 [0.0242, 0.092] | 0.07 [0.0503, 0.124] | 0.0712 [0.0495, 0.131] |
| mean pairwise correlation, 100 ms | 0.0184 [0.0037, 0.0235] | 0.0194 [0.00527, 0.0413] | 0.00144 [0.000126, 0.00454] | 0.0164 [0.00786, 0.0388] | 0.0196 [0.00287, 0.0371] |
| PC1 autocorrelation time (s) | 1.73 [0.14, 2.27] | 2.82 [0.249, 696] | 2.76 [0.38, 7.21] | 2.77 [2.11, 4.65] | 2.32 [0.124, 3.93] |
| drift RMS (um) | 2.47 [1.22, 5.04] | 1.54 [0.762, 12.2] | 2.57 [0.974, 8.03] | 1.51 [0.401, 8.81] | 1.51 [0.401, 8.81] |
| wheel peak speed (rad/s) | 2.39 [1.42, 2.57] | 2.47 [1.68, 3.32] | 3.75 [3.5, 3.88] | 2.46 [2.24, 2.8] | 2.46 [2.24, 2.8] |
| wheel movement duration (s) | 0.312 [0.269, 0.351] | 0.329 [0.213, 0.388] | 0.305 [0.295, 0.31] | 0.335 [0.325, 0.345] | 0.335 [0.325, 0.345] |

## Raw AP noise

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | placeholder | ibl_v1 | ibl_v2 |
|---|---|---|---|---|---|
| MAD noise after CAR (uV) | 12.5 [11.9, 14.6] | 12.9 [11.4, 33.4] | 11.4 [9.52, 15] | 16.3 [12, 26.8] | 16.4 [12, 26.8] |
| MAD noise, no CAR (uV) | 13.4 [13.1, 17.5] | 16.9 [13.5, 47] | 11.4 [9.43, 15.1] | 18.6 [12.9, 40.2] | 18.7 [12.9, 40.3] |
| channel correlation near 30 um, CAR | 0.343 [0.269, 0.546] | 0.417 [0.312, 0.739] | 0.643 [0.412, 0.731] | 0.427 [0.404, 0.477] | 0.433 [0.403, 0.471] |
| channel correlation near 100 um, CAR | 0.112 [0.0881, 0.281] | 0.116 [0.0826, 0.282] | 0.385 [0.21, 0.465] | 0.112 [0.109, 0.12] | 0.117 [0.113, 0.122] |
| channel correlation near 300 um, no CAR | 0.21 [0.135, 0.513] | 0.354 [0.0715, 0.962] | 0.00558 [0.00208, 0.0242] | 0.145 [0.0264, 0.578] | 0.145 [0.0269, 0.559] |
| noise PSD ratio, lowest to highest band | 11.1 [5.32, 25.1] | 14.4 [11.6, 88.4] | 16.7 [6.18, 23.9] | 15.7 [14.5, 18.6] | 16.6 [14.9, 20] |
