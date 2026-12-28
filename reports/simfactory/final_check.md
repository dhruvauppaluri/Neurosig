# Final check: synthetic sessions against locked mice

Command: `python -m simfactory.calibrate.final_check --open-locked-mice`. 864 good units from 10 locked insertions, one per mouse.

These mice were not used for fitting, for choosing what to fix, or for any earlier table. They were opened once,
after priors and code were committed. Nothing was changed afterwards.

Distance is the Wasserstein distance divided by the interquartile range of the held-out units, so 0 is identical
and 1 is a shift of one interquartile range. The floor column compares calibration mice with the held-out mice
and is what a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,
and their medians are shown back-transformed. The verdict is for `ibl_v2`.

## Per-unit statistics

| statistic | held-out median | placeholder median | ibl_v1 median | ibl_v2 median | placeholder distance | ibl_v1 distance | ibl_v2 distance | other-mice floor | verdict |
|---|---|---|---|---|---|---|---|---|---|
| firing rate (Hz) | 3.69 | 3.53 | 3.16 | 2.67 | 0.166 | 0.172 | 0.231 | 0.115 | close |
| ISI CV | 1.52 | 1.08 | 1.25 | 1.29 | 0.922 | 0.501 | 0.365 | 0.183 | mismatch |
| local variation | 0.972 | 0.996 | 0.945 | 0.947 | 0.457 | 0.416 | 0.125 | 0.0521 | close |
| ISIs below 10 ms (fraction) | 0.0664 | 0.043 | 0.0389 | 0.02 | 0.183 | 0.236 | 0.22 | 0.125 | close |
| 0.1th percentile ISI (ms) | 2.54 | 2.36 | 3.24 | 2.83 | 0.817 | 0.789 | 0.571 | 0.441 | within mouse-to-mouse range |
| Fano factor, 100 ms | 1.45 | 1.04 | 1.11 | 1.1 | 0.651 | 0.391 | 0.321 | 0.181 | mismatch |
| Fano factor, 1 s | 2.81 | 1.27 | 2.14 | 2.17 | 0.708 | 0.207 | 0.256 | 0.202 | within mouse-to-mouse range |
| correlation with PC1 | 0.0982 | -0.00373 | -0.000679 | 0.0227 | 0.385 | 0.322 | 0.233 | 0.241 | within mouse-to-mouse range |
| correlation with own region | 0.126 | 0.00596 | 0.0623 | 0.0505 | 0.756 | 0.354 | 0.312 | 0.196 | mismatch |
| wheel-speed coefficient | 0.13 | 0.0293 | 0.0211 | 0.0087 | 0.623 | 0.326 | 0.303 | 0.214 | within mouse-to-mouse range |
| contralateral-stimulus coefficient | 0.000193 | 0.000402 | 0.00551 | 0.0039 | 0.554 | 0.286 | 0.172 | 0.169 | within mouse-to-mouse range |
| choice coefficient | -7.46e-05 | -0.00207 | 0.000392 | 0.000893 | 0.34 | 0.216 | 0.154 | 0.169 | within mouse-to-mouse range |
| trough amplitude (uV) | 114 | 91.5 | 121 | 112 | 0.365 | 0.16 | 0.156 | 0.134 | within mouse-to-mouse range |
| trough sigma (ms) | 0.0779 | 0.135 | 0.0701 | 0.0792 | 1.89 | 0.395 | 0.182 | 0.184 | within mouse-to-mouse range |
| trough-to-peak (ms) | 0.5 | 0.567 | 0.433 | 0.467 | 0.404 | 0.29 | 0.277 | 0.184 | close |
| repolarisation ratio | 0.403 | 0.402 | 0.343 | 0.338 | 0.188 | 0.373 | 0.381 | 0.319 | within mouse-to-mouse range |
| footprint length, exponential fit (um) | 20.3 | 129 | 19.9 | 19.6 | 4.85 | 0.169 | 0.177 | 0.135 | within mouse-to-mouse range |
| exponential footprint residual | 0.0981 | 0.0429 | 0.0162 | 0.112 | 0.953 | 1.37 | 0.219 | 0.3 | within mouse-to-mouse range |

## Spread over units

10th / 50th / 90th percentile.

| statistic | held-out mice | calibration mice | placeholder | ibl_v1 | ibl_v2 |
|---|---|---|---|---|---|
| firing rate (Hz) | 0.09 / 3.47 / 16.5 | 0.087 / 2.47 / 15.9 | 0.597 / 3.53 / 18.3 | 0.537 / 3.16 / 16.1 | 0.0733 / 2.67 / 18 |
| ISI CV | 0.979 / 1.52 / 2.39 | 0.865 / 1.4 / 2.55 | 0.969 / 1.08 / 1.23 | 1.04 / 1.25 / 1.77 | 0.897 / 1.29 / 2 |
| local variation | 0.54 / 0.972 / 1.43 | 0.523 / 0.994 / 1.47 | 0.887 / 0.996 / 1.1 | 0.79 / 0.945 / 1.09 | 0.55 / 0.947 / 1.31 |
| ISIs below 10 ms (fraction) | 0 / 0.0664 / 0.243 | 0 / 0.0367 / 0.27 | 0.00649 / 0.043 / 0.191 | 0.00455 / 0.0389 / 0.183 | 0 / 0.02 / 0.242 |
| 0.1th percentile ISI (ms) | 0.888 / 2.54 / 5.74 | 1.35 / 2.9 / 8.11 | 2.16 / 2.36 / 2.73 | 2.28 / 3.24 / 3.71 | 2.2 / 2.83 / 6.68 |
| Fano factor, 100 ms | 0.936 / 1.45 / 2.4 | 0.867 / 1.25 / 2.65 | 0.974 / 1.04 / 1.28 | 0.988 / 1.11 / 1.99 | 0.867 / 1.1 / 2.62 |
| Fano factor, 1 s | 1.11 / 2.81 / 6.39 | 0.993 / 2.26 / 7.03 | 0.999 / 1.27 / 3.02 | 1.12 / 2.14 / 7.42 | 0.977 / 2.17 / 8.46 |
| correlation with PC1 | -0.193 / 0.0982 / 0.393 | -0.276 / 0.0265 / 0.38 | -0.218 / -0.00373 / 0.233 | -0.306 / -0.000679 / 0.373 | -0.273 / 0.0227 / 0.386 |
| correlation with own region | -0.00953 / 0.126 / 0.308 | -0.0367 / 0.0912 / 0.281 | -0.0466 / 0.00596 / 0.0712 | -0.0156 / 0.0623 / 0.2 | -0.0385 / 0.0505 / 0.284 |
| wheel-speed coefficient | -0.283 / 0.13 / 1.07 | -0.353 / 0.0217 / 0.93 | -0.0833 / 0.0293 / 0.252 | -0.278 / 0.0211 / 0.758 | -0.29 / 0.0087 / 0.732 |
| contralateral-stimulus coefficient | -0.129 / 0.000193 / 0.235 | -0.128 / -0.000186 / 0.197 | -0.0573 / 0.000402 / 0.075 | -0.0917 / 0.00551 / 0.151 | -0.0976 / 0.0039 / 0.185 |
| choice coefficient | -0.106 / -7.46e-05 / 0.105 | -0.0983 / -2.19e-05 / 0.094 | -0.0652 / -0.00207 / 0.0602 | -0.0869 / 0.000392 / 0.0685 | -0.1 / 0.000893 / 0.0828 |
| trough amplitude (uV) | 59.1 / 114 / 223 | 47.8 / 106 / 224 | 51.2 / 91.5 / 162 | 60.6 / 121 / 252 | 52.8 / 112 / 254 |
| trough sigma (ms) | 0.0516 / 0.0779 / 0.105 | 0.045 / 0.0734 / 0.105 | 0.0708 / 0.135 / 0.177 | 0.0417 / 0.0701 / 0.0965 | 0.0462 / 0.0792 / 0.113 |
| trough-to-peak (ms) | 0.233 / 0.5 / 0.633 | 0.2 / 0.5 / 0.7 | 0.267 / 0.567 / 0.7 | 0.2 / 0.433 / 0.667 | 0.2 / 0.467 / 0.7 |
| repolarisation ratio | 0.243 / 0.403 / 0.573 | 0.199 / 0.326 / 0.558 | 0.241 / 0.402 / 0.669 | 0.154 / 0.343 / 0.612 | 0.152 / 0.338 / 0.606 |
| footprint length, exponential fit (um) | 12.1 / 20.3 / 29.8 | 11.6 / 19.7 / 30.1 | 99.4 / 129 / 175 | 11.3 / 19.9 / 28.5 | 9.49 / 19.6 / 29.3 |
| exponential footprint residual | 0.0573 / 0.0981 / 0.193 | 0.0642 / 0.114 / 0.233 | 0.0274 / 0.0429 / 0.0708 | 0.00651 / 0.0162 / 0.0269 | 0.0512 / 0.112 / 0.217 |

## Per-session statistics

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | placeholder | ibl_v1 | ibl_v2 |
|---|---|---|---|---|---|
| PC1 variance fraction | 0.0741 [0.0578, 0.0945] | 0.0804 [0.0514, 0.123] | 0.0438 [0.0214, 0.0689] | 0.0725 [0.0507, 0.107] | 0.0788 [0.0401, 0.124] |
| mean pairwise correlation, 100 ms | 0.0215 [-0.000521, 0.0395] | 0.0194 [0.00527, 0.0413] | 0.00201 [0.000334, 0.00494] | 0.018 [0.00893, 0.0372] | 0.0168 [0.00689, 0.0377] |
| PC1 autocorrelation time (s) | 1.27 [0.258, 2.69] | 2.82 [0.249, 696] | 2.81 [0.304, 7.69] | 2.71 [0.154, 4.57] | 2.42 [0.136, 3.82] |
| drift RMS (um) | 2.37 [1.1, 24.7] | 1.54 [0.762, 12.2] | 2.57 [0.974, 8.03] | 1.51 [0.401, 8.81] | 1.51 [0.401, 8.81] |
| wheel peak speed (rad/s) | 2.32 [1.77, 3.42] | 2.47 [1.68, 3.32] | 3.75 [3.5, 3.88] | 2.46 [2.24, 2.8] | 2.46 [2.24, 2.8] |
| wheel movement duration (s) | 0.323 [0.214, 0.463] | 0.329 [0.213, 0.388] | 0.305 [0.295, 0.31] | 0.335 [0.325, 0.345] | 0.335 [0.325, 0.345] |

## Raw AP noise

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | placeholder | ibl_v1 | ibl_v2 |
|---|---|---|---|---|---|
| MAD noise after CAR (uV) | 14.1 [10.7, 26.6] | 12.9 [11.4, 33.4] | 11.4 [9.52, 15] | 16.3 [12, 26.8] | 16.4 [12, 26.8] |
| MAD noise, no CAR (uV) | 15.8 [11.6, 32.3] | 16.9 [13.5, 47] | 11.4 [9.43, 15.1] | 18.6 [12.9, 40.2] | 18.7 [12.9, 40.3] |
| channel correlation near 30 um, CAR | 0.42 [0.297, 0.801] | 0.417 [0.312, 0.739] | 0.643 [0.412, 0.731] | 0.427 [0.404, 0.477] | 0.433 [0.403, 0.471] |
| channel correlation near 100 um, CAR | 0.141 [0.0759, 0.502] | 0.116 [0.0826, 0.282] | 0.385 [0.21, 0.465] | 0.112 [0.109, 0.12] | 0.117 [0.113, 0.122] |
| channel correlation near 300 um, no CAR | 0.23 [0.0576, 0.633] | 0.354 [0.0715, 0.962] | 0.00558 [0.00208, 0.0242] | 0.145 [0.0264, 0.578] | 0.145 [0.0269, 0.559] |
| noise PSD ratio, lowest to highest band | 19.6 [11, 37.3] | 14.4 [11.6, 88.4] | 16.7 [6.18, 23.9] | 15.7 [14.5, 18.6] | 16.6 [14.9, 20] |

## Summary counts

```json
{
 "n_statistics": 18,
 "closer_than_previous": 14,
 "mean_distance": {
  "ibl_v1": 0.3876540122962297,
  "ibl_v2": 0.258507471848741,
  "calibration_mice": 0.19678311224705214
 },
 "verdict_counts": {
  "ibl_v1": {
   "close": 3,
   "mismatch": 8,
   "within mouse-to-mouse range": 7
  },
  "ibl_v2": {
   "close": 4,
   "mismatch": 3,
   "within mouse-to-mouse range": 11
  }
 }
}
```
