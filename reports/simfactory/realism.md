# Synthetic sessions against validation mice

Command: `python -m simfactory.calibrate.realism`. 540 good units from 6 validation insertions, one per mouse. The locked split was not read.

Priors v1.2 followed a first look at this table with v1.1. The changes (noise colour and spread, wheel movement,
spike shape) were fitted to calibration mice, where the same gaps were visible; no target came from this table.
The locked mice remain the only fully unseen check.

Distance is the Wasserstein distance divided by the validation interquartile range, so 0 is identical and 1 is
a shift of one interquartile range. The last distance column compares calibration mice with validation mice and
is the floor a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,
and their medians are shown back-transformed.

## Per-unit statistics

| statistic | validation median | placeholder median | ibl_v1 median | placeholder distance | ibl_v1 distance | other-mice floor | verdict |
|---|---|---|---|---|---|---|---|
| firing rate (Hz) | 2.34 | 3.73 | 3.34 | 0.391 | 0.307 | 0.0954 | mismatch |
| ISI CV | 1.5 | 1.07 | 1.26 | 0.781 | 0.424 | 0.15 | mismatch |
| local variation | 1.01 | 0.991 | 0.944 | 0.416 | 0.408 | 0.0725 | mismatch |
| ISIs below 10 ms (fraction) | 0.0253 | 0.0468 | 0.0389 | 0.295 | 0.137 | 0.309 | within mouse-to-mouse range |
| 0.1th percentile ISI (ms) | 3.02 | 2.34 | 3.23 | 0.716 | 0.549 | 0.105 | mismatch |
| Fano factor, 100 ms | 1.31 | 1.04 | 1.11 | 0.519 | 0.262 | 0.144 | close |
| Fano factor, 1 s | 2.5 | 1.31 | 2.13 | 0.556 | 0.118 | 0.119 | within mouse-to-mouse range |
| correlation with PC1 | -0.0185 | 0.00518 | 0.0145 | 0.17 | 0.154 | 0.276 | within mouse-to-mouse range |
| correlation with own region | 0.0598 | 0.00414 | 0.0626 | 0.568 | 0.152 | 0.185 | within mouse-to-mouse range |
| wheel-speed coefficient | 0.0149 | 0.0265 | 0.0328 | 0.532 | 0.195 | 0.357 | within mouse-to-mouse range |
| contralateral-stimulus coefficient | 1.96e-05 | 0.00399 | 0.00716 | 0.547 | 0.293 | 0.276 | within mouse-to-mouse range |
| choice coefficient | 0 | 0.00058 | -0.00132 | 0.33 | 0.315 | 0.291 | within mouse-to-mouse range |
| trough amplitude (uV) | 98.2 | 91.4 | 125 | 0.0889 | 0.444 | 0.216 | mismatch |
| trough sigma (ms) | 0.0791 | 0.137 | 0.0708 | 1.94 | 0.467 | 0.283 | mismatch |
| trough-to-peak (ms) | 0.567 | 0.567 | 0.467 | 0.206 | 0.535 | 0.36 | within mouse-to-mouse range |
| repolarisation ratio | 0.334 | 0.397 | 0.34 | 0.426 | 0.259 | 0.147 | close |
| footprint length, exponential fit (um) | 20.2 | 117 | 20.3 | 4.84 | 0.182 | 0.175 | within mouse-to-mouse range |
| exponential footprint residual | 0.0945 | 0.0175 | 1.16e-14 | 1.5 | 1.85 | 0.43 | mismatch |

## Per-session statistics

Median [min, max] over sessions.

| statistic | validation mice | calibration mice | placeholder | ibl_v1 |
|---|---|---|---|---|
| PC1 variance fraction | 0.0641 [0.038, 0.0935] | 0.0804 [0.0514, 0.123] | 0.0392 [0.0242, 0.092] | 0.07 [0.0503, 0.124] |
| mean pairwise correlation, 100 ms | 0.0184 [0.0037, 0.0235] | 0.0194 [0.00527, 0.0413] | 0.00144 [0.000126, 0.00454] | 0.0164 [0.00786, 0.0388] |
| PC1 autocorrelation time (s) | 1.73 [0.14, 2.27] | 2.82 [0.249, 696] | 2.76 [0.38, 7.21] | 2.77 [2.11, 4.65] |
| drift RMS (um) | 2.47 [1.22, 5.04] | 1.54 [0.762, 12.2] | 2.57 [0.974, 8.03] | 1.51 [0.401, 8.81] |
| wheel peak speed (rad/s) | 2.39 [1.42, 2.57] | 2.47 [1.68, 3.32] | 3.75 [3.5, 3.88] | 2.46 [2.24, 2.8] |
| wheel movement duration (s) | 0.312 [0.269, 0.351] | 0.329 [0.213, 0.388] | 0.305 [0.295, 0.31] | 0.335 [0.325, 0.345] |

## Raw AP noise

Median [min, max] over sessions.

| statistic | validation mice | calibration mice | placeholder | ibl_v1 |
|---|---|---|---|---|
| MAD noise after CAR (uV) | 12.5 [11.9, 14.6] | 12.9 [11.4, 33.4] | 11.4 [9.52, 15] | 16.3 [12, 26.8] |
| MAD noise, no CAR (uV) | 13.4 [13.1, 17.5] | 16.9 [13.5, 47] | 11.4 [9.43, 15.1] | 18.6 [12.9, 40.2] |
| channel correlation near 30 um, CAR | 0.343 [0.269, 0.546] | 0.417 [0.312, 0.739] | 0.643 [0.412, 0.731] | 0.427 [0.404, 0.477] |
| channel correlation near 100 um, CAR | 0.112 [0.0881, 0.281] | 0.116 [0.0826, 0.282] | 0.385 [0.21, 0.465] | 0.112 [0.109, 0.12] |
| channel correlation near 300 um, no CAR | 0.21 [0.135, 0.513] | 0.354 [0.0715, 0.962] | 0.00558 [0.00208, 0.0242] | 0.145 [0.0264, 0.578] |
| noise PSD ratio, lowest to highest band | 11.1 [5.32, 25.1] | 14.4 [11.6, 88.4] | 16.7 [6.18, 23.9] | 15.7 [14.5, 18.6] |
