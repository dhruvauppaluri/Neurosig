# Final check of ibl_v3: synthetic sessions against nine unopened mice

Command: `python -m simfactory.calibrate.realism_v3 --open-test-mice`. 777 good units from 9 test insertions, one per mouse.

These mice were not used for fitting, for choosing what to fix, or for any earlier table. They were opened once,
after priors, code and rules were committed. Nothing was changed afterwards.

Distance is the Wasserstein distance divided by the interquartile range of the held-out units, so 0 is identical
and 1 is a shift of one interquartile range. The floor column compares calibration mice with the held-out mice
and is what a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,
and their medians are shown back-transformed. The verdict is for `ibl_v3`.

## Per-unit statistics

| statistic | held-out median | ibl_v1 median | ibl_v2 median | ibl_v3 median | ibl_v1 distance | ibl_v2 distance | ibl_v3 distance | other-mice floor | verdict |
|---|---|---|---|---|---|---|---|---|---|
| firing rate (Hz) | 2.54 | 3.29 | 2.61 | 2.09 | 0.215 | 0.185 | 0.149 | 0.0662 | close |
| ISI CV | 1.47 | 1.27 | 1.28 | 1.46 | 0.415 | 0.301 | 0.113 | 0.0521 | close |
| local variation | 1.04 | 0.947 | 0.929 | 1.02 | 0.43 | 0.233 | 0.0704 | 0.0461 | within mouse-to-mouse range |
| ISIs below 10 ms (fraction) | 0.0379 | 0.0417 | 0.0216 | 0.0368 | 0.183 | 0.154 | 0.0708 | 0.0548 | within mouse-to-mouse range |
| 0.1th percentile ISI (ms) | 3.06 | 3.21 | 2.72 | 2.61 | 0.469 | 0.329 | 0.21 | 0.0938 | close |
| Fano factor, 100 ms | 1.31 | 1.13 | 1.11 | 1.23 | 0.291 | 0.199 | 0.102 | 0.0732 | within mouse-to-mouse range |
| Fano factor, 1 s | 2.44 | 2.27 | 2.12 | 2.43 | 0.11 | 0.13 | 0.0677 | 0.0528 | within mouse-to-mouse range |
| correlation with PC1 | 0.0738 | 0.00235 | 0.0119 | 0.00747 | 0.364 | 0.281 | 0.304 | 0.339 | within mouse-to-mouse range |
| correlation with own region | 0.0907 | 0.0726 | 0.0565 | 0.0636 | 0.228 | 0.177 | 0.148 | 0.0852 | close |
| wheel-speed coefficient | 0.00828 | 0.0153 | 0.00783 | 0.00517 | 0.152 | 0.117 | 0.349 | 0.11 | mismatch |
| contralateral-stimulus coefficient | 0 | 0.00677 | 0.000882 | -2.18e-05 | 0.392 | 0.195 | 0.367 | 0.241 | mismatch |
| choice coefficient | 0 | -0.00167 | -0.0013 | 0.000162 | 0.2 | 0.151 | 0.0992 | 0.14 | within mouse-to-mouse range |
| trough amplitude (uV) | 110 | 121 | 112 | 115 | 0.167 | 0.109 | 0.114 | 0.0388 | close |
| trough sigma (ms) | 0.0705 | 0.0701 | 0.0792 | 0.0801 | 0.143 | 0.293 | 0.353 | 0.129 | mismatch |
| trough-to-peak (ms) | 0.5 | 0.433 | 0.467 | 0.467 | 0.132 | 0.0833 | 0.0866 | 0.0602 | within mouse-to-mouse range |
| repolarisation ratio | 0.317 | 0.343 | 0.338 | 0.363 | 0.287 | 0.266 | 0.307 | 0.193 | mismatch |
| footprint length, exponential fit (um) | 20.5 | 19.9 | 19.6 | 20.1 | 0.234 | 0.256 | 0.274 | 0.111 | close |
| exponential footprint residual | 0.104 | 0.0162 | 0.112 | 0.113 | 1.44 | 0.139 | 0.114 | 0.157 | within mouse-to-mouse range |

## Spread over units

10th / 50th / 90th percentile.

| statistic | held-out mice | calibration mice | ibl_v1 | ibl_v2 | ibl_v3 |
|---|---|---|---|---|---|
| firing rate (Hz) | 0.0367 / 2.21 / 16.9 | 0.0367 / 2.33 / 13.9 | 0.55 / 3.29 / 18.1 | 0.0753 / 2.61 / 20.7 | 0.0533 / 2.04 / 18.5 |
| ISI CV | 0.876 / 1.47 / 2.54 | 0.897 / 1.47 / 2.46 | 1.04 / 1.27 / 1.8 | 0.9 / 1.28 / 1.95 | 0.931 / 1.46 / 2.27 |
| local variation | 0.477 / 1.04 / 1.56 | 0.497 / 1.01 / 1.54 | 0.757 / 0.947 / 1.1 | 0.552 / 0.929 / 1.31 | 0.564 / 1.02 / 1.55 |
| ISIs below 10 ms (fraction) | 0 / 0.0379 / 0.312 | 0 / 0.0401 / 0.285 | 0.00499 / 0.0417 / 0.226 | 0 / 0.0216 / 0.263 | 0 / 0.0368 / 0.34 |
| 0.1th percentile ISI (ms) | 1.38 / 3.06 / 8.93 | 1.33 / 2.87 / 7.9 | 2.25 / 3.21 / 3.7 | 2.18 / 2.72 / 5.89 | 1.28 / 2.61 / 6.44 |
| Fano factor, 100 ms | 0.839 / 1.31 / 2.69 | 0.874 / 1.29 / 2.5 | 0.993 / 1.13 / 2.19 | 0.903 / 1.11 / 2.59 | 0.892 / 1.23 / 2.62 |
| Fano factor, 1 s | 1 / 2.44 / 7.73 | 1 / 2.43 / 6.46 | 1.14 / 2.27 / 8.78 | 0.996 / 2.12 / 8.92 | 1.07 / 2.43 / 6.96 |
| correlation with PC1 | -0.159 / 0.0738 / 0.466 | -0.327 / 0.00759 / 0.342 | -0.373 / 0.00235 / 0.347 | -0.308 / 0.0119 / 0.384 | -0.252 / 0.00747 / 0.313 |
| correlation with own region | -0.0362 / 0.0907 / 0.29 | -0.0282 / 0.0826 / 0.302 | -0.0073 / 0.0726 / 0.225 | -0.0434 / 0.0565 / 0.266 | -0.0286 / 0.0636 / 0.268 |
| wheel-speed coefficient | -0.392 / 0.00828 / 0.891 | -0.325 / 0.0188 / 0.983 | -0.32 / 0.0153 / 0.794 | -0.343 / 0.00783 / 0.837 | -0.267 / 0.00517 / 0.624 |
| contralateral-stimulus coefficient | -0.149 / 0 / 0.244 | -0.12 / 0 / 0.207 | -0.0965 / 0.00677 / 0.175 | -0.124 / 0.000882 / 0.226 | -0.11 / -2.18e-05 / 0.184 |
| choice coefficient | -0.112 / 0 / 0.132 | -0.0963 / 0 / 0.111 | -0.106 / -0.00167 / 0.0893 | -0.108 / -0.0013 / 0.0967 | -0.108 / 0.000162 / 0.119 |
| trough amplitude (uV) | 55.9 / 110 / 211 | 55.7 / 108 / 218 | 60.6 / 121 / 252 | 52.8 / 112 / 254 | 59.2 / 115 / 242 |
| trough sigma (ms) | 0.0449 / 0.0705 / 0.103 | 0.047 / 0.0739 / 0.105 | 0.0417 / 0.0701 / 0.0965 | 0.0462 / 0.0792 / 0.113 | 0.0506 / 0.0801 / 0.115 |
| trough-to-peak (ms) | 0.2 / 0.5 / 0.7 | 0.2 / 0.5 / 0.7 | 0.2 / 0.433 / 0.667 | 0.2 / 0.467 / 0.7 | 0.2 / 0.467 / 0.667 |
| repolarisation ratio | 0.203 / 0.317 / 0.526 | 0.211 / 0.353 / 0.558 | 0.154 / 0.343 / 0.612 | 0.152 / 0.338 / 0.606 | 0.232 / 0.363 / 0.57 |
| footprint length, exponential fit (um) | 12.8 / 20.5 / 30.5 | 12.2 / 20.1 / 29.6 | 11.3 / 19.9 / 28.5 | 9.49 / 19.6 / 29.3 | 8.59 / 20.1 / 28.5 |
| exponential footprint residual | 0.0582 / 0.104 / 0.209 | 0.0622 / 0.113 / 0.226 | 0.00651 / 0.0162 / 0.0269 | 0.0512 / 0.112 / 0.217 | 0.0514 / 0.113 / 0.208 |

## Per-session statistics

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | ibl_v1 | ibl_v2 | ibl_v3 |
|---|---|---|---|---|---|
| PC1 variance fraction | 0.0779 [0.0566, 0.177] | 0.0718 [0.0345, 0.152] | 0.077 [0.0401, 0.191] | 0.075 [0.0399, 0.228] | 0.0572 [0.0255, 0.237] |
| mean pairwise correlation, 100 ms | 0.0242 [0.0139, 0.0391] | 0.0164 [0.00446, 0.0738] | 0.0241 [0.00422, 0.0536] | 0.0166 [-0.0117, 0.0543] | 0.0155 [0.00438, 0.106] |
| PC1 autocorrelation time (s) | 1.46 [0.147, 2.97] | 2.26 [0.166, 696] | 2.87 [0.578, 4.6] | 2.27 [0.127, 5.18] | 2.03 [0.157, 3.94] |
| drift RMS (um) | 2.76 [1.03, 9.99] | 2.41 [0.618, 23.1] | 1.86 [0.476, 12.6] | 1.86 [0.476, 12.6] | 2.77 [0.88, 10] |
| wheel peak speed (rad/s) | 2.31 [1.28, 3.13] | 2.23 [1.66, 4.25] | 2.46 [2.19, 2.76] | 2.46 [2.19, 2.76] | 2.21 [1.96, 2.49] |
| wheel movement duration (s) | 0.299 [0.197, 0.672] | 0.297 [0.213, 0.62] | 0.335 [0.315, 0.35] | 0.335 [0.315, 0.35] | 0.3 [0.285, 0.315] |

## Raw AP noise

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | ibl_v1 | ibl_v2 | ibl_v3 |
|---|---|---|---|---|---|
| MAD noise after CAR (uV) | 12.1 [9.57, 17.6] | 12.9 [9.74, 35.8] | 16.3 [12, 26.8] | 16.4 [12, 26.8] | 15 [11.5, 21.6] |
| MAD noise, no CAR (uV) | 15.9 [11.9, 19.3] | 15.7 [11, 47] | 18.6 [12.9, 40.2] | 18.7 [12.9, 40.3] | 16.5 [12, 31.5] |
| channel correlation near 30 um, CAR | 0.392 [0.326, 0.566] | 0.407 [0.186, 0.751] | 0.427 [0.404, 0.477] | 0.433 [0.403, 0.471] | 0.425 [0.379, 0.52] |
| channel correlation near 100 um, CAR | 0.14 [0.0829, 0.214] | 0.13 [0.0506, 0.374] | 0.112 [0.109, 0.12] | 0.117 [0.113, 0.122] | 0.125 [0.112, 0.135] |
| channel correlation near 300 um, no CAR | 0.541 [0.0672, 0.68] | 0.314 [0.0585, 0.962] | 0.145 [0.0264, 0.578] | 0.145 [0.0269, 0.559] | 0.101 [0.0341, 0.512] |
| noise PSD ratio, lowest to highest band | 15.3 [8.57, 17.1] | 14.6 [6.69, 92.2] | 15.7 [14.5, 18.6] | 16.6 [14.9, 20] | 15 [12, 23] |

## Shared rate covariance by distance along the probe

Covariance of relative rates in 20 ms bins at lag 0, 0.1 s and 0.4 s.

| distance from (um) | held_out_mice | calibration_mice | ibl_v2 | ibl_v3 |
|---|---|---|---|---|
| 0 | 0.421 / 0.063 / 0.032 | 0.444 / 0.097 / 0.046 | 0.204 / 0.160 / 0.070 | 0.409 / 0.106 / 0.020 |
| 40 | 0.305 / 0.065 / 0.021 | 0.333 / 0.083 / 0.041 | 0.192 / 0.154 / 0.052 | 0.340 / 0.087 / 0.021 |
| 100 | 0.284 / 0.063 / 0.029 | 0.238 / 0.068 / 0.031 | 0.192 / 0.151 / 0.047 | 0.289 / 0.074 / 0.016 |
| 200 | 0.228 / 0.052 / 0.026 | 0.172 / 0.062 / 0.027 | 0.177 / 0.136 / 0.034 | 0.212 / 0.072 / 0.012 |
| 400 | 0.154 / 0.065 / 0.038 | 0.111 / 0.049 / 0.020 | 0.122 / 0.093 / 0.024 | 0.129 / 0.060 / 0.008 |
| 800 | 0.102 / 0.052 / 0.033 | 0.061 / 0.034 / 0.011 | 0.119 / 0.089 / 0.012 | 0.081 / 0.051 / 0.006 |
| 1600 | 0.045 / 0.030 / 0.015 | 0.040 / 0.025 / 0.009 | 0.101 / 0.075 / 0.013 | 0.051 / 0.039 / 0.005 |

## Answers

```json
{
 "mean_distance": {
  "ibl_v1": 0.3249362748973894,
  "ibl_v2": 0.19993045054460468,
  "ibl_v3": 0.18318591182222932,
  "calibration_mice": 0.11354442845739945
 },
 "n_statistics": 18,
 "ibl_v3_closer_than_ibl_v2": 10,
 "verdict_counts_ibl_v3": {
  "close": 6,
  "mismatch": 4,
  "within mouse-to-mouse range": 8
 },
 "real_against_real_quantiles_5_50_95": [
  0.10538831682948636,
  0.14105137580489313,
  0.19425140712103806
 ],
 "share_of_real_draws_farther_than_ibl_v3": 0.09,
 "covariance_mean_absolute_error": {
  "calibration_mice": 0.014322080925817285,
  "ibl_v2": 0.036219536125787044,
  "ibl_v3": 0.013127578029298556
 },
 "ibl_v3_minus_ibl_v2_interval": [
  -0.04098093554810781,
  0.018281166174328976
 ]
}
```
