# ibl_v3 against validation mice (development)

Command: `python -m simfactory.calibrate.realism_v3 --develop`. 540 good units from 6 validation insertions, one per mouse.

These six validation mice were already looked at while `ibl_v1` and `ibl_v2` were made, so this is a development
table. All fitted values come from calibration mice. The unopened mice are in final_check_v3.md.

Distance is the Wasserstein distance divided by the interquartile range of the held-out units, so 0 is identical
and 1 is a shift of one interquartile range. The floor column compares calibration mice with the held-out mice
and is what a perfect model would reach. Rates and other positive quantities are compared on a log10 scale,
and their medians are shown back-transformed. The verdict is for `ibl_v3`.

## Per-unit statistics

| statistic | held-out median | ibl_v1 median | ibl_v2 median | ibl_v3 median | ibl_v1 distance | ibl_v2 distance | ibl_v3 distance | other-mice floor | verdict |
|---|---|---|---|---|---|---|---|---|---|
| firing rate (Hz) | 2.34 | 3.16 | 2.55 | 2.16 | 0.268 | 0.176 | 0.142 | 0.0615 | close |
| ISI CV | 1.5 | 1.29 | 1.29 | 1.43 | 0.371 | 0.342 | 0.131 | 0.0762 | close |
| local variation | 1.01 | 0.948 | 0.938 | 1.02 | 0.376 | 0.162 | 0.109 | 0.11 | within mouse-to-mouse range |
| ISIs below 10 ms (fraction) | 0.0253 | 0.0423 | 0.0209 | 0.0345 | 0.228 | 0.246 | 0.511 | 0.359 | within mouse-to-mouse range |
| 0.1th percentile ISI (ms) | 3.02 | 3.2 | 2.74 | 2.84 | 0.548 | 0.379 | 0.171 | 0.104 | close |
| Fano factor, 100 ms | 1.31 | 1.14 | 1.11 | 1.21 | 0.234 | 0.271 | 0.155 | 0.114 | within mouse-to-mouse range |
| Fano factor, 1 s | 2.5 | 2.36 | 2.12 | 2.37 | 0.137 | 0.189 | 0.0651 | 0.0383 | within mouse-to-mouse range |
| correlation with PC1 | -0.0185 | 0.0182 | 0.00749 | 0.00489 | 0.207 | 0.221 | 0.122 | 0.155 | within mouse-to-mouse range |
| correlation with own region | 0.0598 | 0.0761 | 0.0538 | 0.0583 | 0.106 | 0.127 | 0.0571 | 0.188 | within mouse-to-mouse range |
| wheel-speed coefficient | 0.0149 | 0.0217 | 0.00905 | 0.00363 | 0.228 | 0.288 | 0.178 | 0.404 | within mouse-to-mouse range |
| contralateral-stimulus coefficient | 1.96e-05 | 0.00247 | 0.00148 | -0.000253 | 0.284 | 0.21 | 0.257 | 0.193 | within mouse-to-mouse range |
| choice coefficient | 0 | -0.000517 | 0.000532 | 8.56e-05 | 0.282 | 0.275 | 0.303 | 0.218 | within mouse-to-mouse range |
| trough amplitude (uV) | 98.2 | 121 | 112 | 116 | 0.388 | 0.285 | 0.335 | 0.216 | mismatch |
| trough sigma (ms) | 0.0791 | 0.0701 | 0.0792 | 0.0779 | 0.484 | 0.206 | 0.151 | 0.259 | within mouse-to-mouse range |
| trough-to-peak (ms) | 0.567 | 0.433 | 0.467 | 0.467 | 0.564 | 0.454 | 0.59 | 0.326 | mismatch |
| repolarisation ratio | 0.334 | 0.343 | 0.338 | 0.373 | 0.289 | 0.273 | 0.224 | 0.136 | close |
| footprint length, exponential fit (um) | 20.2 | 19.9 | 19.6 | 20.1 | 0.209 | 0.227 | 0.191 | 0.0967 | close |
| exponential footprint residual | 0.0945 | 0.0162 | 0.112 | 0.113 | 1.57 | 0.306 | 0.27 | 0.359 | within mouse-to-mouse range |

## Spread over units

10th / 50th / 90th percentile.

| statistic | held-out mice | calibration mice | ibl_v1 | ibl_v2 | ibl_v3 |
|---|---|---|---|---|---|
| firing rate (Hz) | 0.0797 / 2.27 / 11 | 0.0367 / 2.33 / 13.9 | 0.521 / 3.16 / 16.8 | 0.07 / 2.55 / 18.9 | 0.0533 / 2.09 / 17.9 |
| ISI CV | 0.981 / 1.5 / 2.45 | 0.897 / 1.47 / 2.46 | 1.05 / 1.29 / 1.84 | 0.894 / 1.29 / 1.99 | 0.944 / 1.43 / 2.33 |
| local variation | 0.573 / 1.01 / 1.42 | 0.497 / 1.01 / 1.54 | 0.775 / 0.948 / 1.1 | 0.553 / 0.938 / 1.31 | 0.564 / 1.02 / 1.57 |
| ISIs below 10 ms (fraction) | 0 / 0.0253 / 0.193 | 0 / 0.0401 / 0.285 | 0.00447 / 0.0423 / 0.237 | 0 / 0.0209 / 0.286 | 0 / 0.0345 / 0.358 |
| 0.1th percentile ISI (ms) | 1.32 / 3.02 / 8.4 | 1.33 / 2.87 / 7.9 | 2.25 / 3.2 / 3.68 | 2.18 / 2.74 / 5.76 | 1.26 / 2.84 / 8.4 |
| Fano factor, 100 ms | 0.919 / 1.31 / 2.29 | 0.874 / 1.29 / 2.5 | 0.995 / 1.14 / 2.26 | 0.894 / 1.11 / 2.87 | 0.878 / 1.21 / 2.64 |
| Fano factor, 1 s | 1.08 / 2.5 / 6.16 | 1 / 2.43 / 6.46 | 1.14 / 2.36 / 9.1 | 1.01 / 2.12 / 9.2 | 1.07 / 2.37 / 7.16 |
| correlation with PC1 | -0.328 / -0.0185 / 0.249 | -0.327 / 0.00759 / 0.342 | -0.317 / 0.0182 / 0.398 | -0.316 / 0.00749 / 0.399 | -0.296 / 0.00489 / 0.311 |
| correlation with own region | -0.0241 / 0.0598 / 0.241 | -0.0282 / 0.0826 / 0.302 | -0.00604 / 0.0761 / 0.254 | -0.0504 / 0.0538 / 0.295 | -0.0378 / 0.0583 / 0.244 |
| wheel-speed coefficient | -0.263 / 0.0149 / 0.619 | -0.325 / 0.0188 / 0.983 | -0.326 / 0.0217 / 0.808 | -0.34 / 0.00905 / 0.856 | -0.254 / 0.00363 / 0.607 |
| contralateral-stimulus coefficient | -0.112 / 1.96e-05 / 0.267 | -0.12 / 0 / 0.207 | -0.0974 / 0.00247 / 0.151 | -0.127 / 0.00148 / 0.207 | -0.12 / -0.000253 / 0.193 |
| choice coefficient | -0.0713 / 0 / 0.126 | -0.0963 / 0 / 0.111 | -0.1 / -0.000517 / 0.09 | -0.106 / 0.000532 / 0.0974 | -0.116 / 8.56e-05 / 0.111 |
| trough amplitude (uV) | 51.2 / 98.2 / 173 | 55.7 / 108 / 218 | 60.6 / 121 / 252 | 52.8 / 112 / 254 | 57.9 / 116 / 245 |
| trough sigma (ms) | 0.055 / 0.0791 / 0.11 | 0.047 / 0.0739 / 0.105 | 0.0417 / 0.0701 / 0.0965 | 0.0462 / 0.0792 / 0.113 | 0.0488 / 0.0779 / 0.112 |
| trough-to-peak (ms) | 0.297 / 0.567 / 0.7 | 0.2 / 0.5 / 0.7 | 0.2 / 0.433 / 0.667 | 0.2 / 0.467 / 0.7 | 0.2 / 0.467 / 0.667 |
| repolarisation ratio | 0.212 / 0.334 / 0.522 | 0.211 / 0.353 / 0.558 | 0.154 / 0.343 / 0.612 | 0.152 / 0.338 / 0.606 | 0.229 / 0.373 / 0.581 |
| footprint length, exponential fit (um) | 12.9 / 20.2 / 27.7 | 12.2 / 20.1 / 29.6 | 11.3 / 19.9 / 28.5 | 9.49 / 19.6 / 29.3 | 9.35 / 20.1 / 29.4 |
| exponential footprint residual | 0.0548 / 0.0945 / 0.187 | 0.0622 / 0.113 / 0.226 | 0.00651 / 0.0162 / 0.0269 | 0.0512 / 0.112 / 0.217 | 0.0551 / 0.113 / 0.206 |

## Per-session statistics

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | ibl_v1 | ibl_v2 | ibl_v3 |
|---|---|---|---|---|---|
| PC1 variance fraction | 0.0641 [0.038, 0.0935] | 0.0718 [0.0345, 0.152] | 0.0818 [0.0478, 0.149] | 0.0792 [0.0427, 0.154] | 0.0598 [0.03, 0.108] |
| mean pairwise correlation, 100 ms | 0.0184 [0.0037, 0.0235] | 0.0164 [0.00446, 0.0738] | 0.0245 [0.00533, 0.0631] | 0.0168 [0.0046, 0.053] | 0.0129 [0.00262, 0.0406] |
| PC1 autocorrelation time (s) | 1.73 [0.14, 2.27] | 2.26 [0.166, 696] | 2.79 [0.17, 4.39] | 2.22 [0.133, 6.37] | 2.25 [0.132, 2.98] |
| drift RMS (um) | 2.47 [1.22, 5.04] | 2.41 [0.618, 23.1] | 1.86 [0.476, 12.6] | 1.86 [0.476, 12.6] | 2.77 [0.88, 10] |
| wheel peak speed (rad/s) | 2.39 [1.42, 2.57] | 2.23 [1.66, 4.25] | 2.46 [2.19, 2.76] | 2.46 [2.19, 2.76] | 2.21 [1.96, 2.49] |
| wheel movement duration (s) | 0.312 [0.269, 0.351] | 0.297 [0.213, 0.62] | 0.335 [0.315, 0.35] | 0.335 [0.315, 0.35] | 0.3 [0.285, 0.315] |

## Raw AP noise

Median [min, max] over sessions.

| statistic | held-out mice | calibration mice | ibl_v1 | ibl_v2 | ibl_v3 |
|---|---|---|---|---|---|
| MAD noise after CAR (uV) | 12.5 [11.9, 14.6] | 12.9 [9.74, 35.8] | 16.3 [12, 26.8] | 16.4 [12, 26.8] | 15.1 [12, 22.2] |
| MAD noise, no CAR (uV) | 13.4 [13.1, 17.5] | 15.7 [11, 47] | 18.6 [12.9, 40.2] | 18.7 [12.9, 40.3] | 17.1 [12.6, 32] |
| channel correlation near 30 um, CAR | 0.343 [0.269, 0.546] | 0.407 [0.186, 0.751] | 0.427 [0.404, 0.477] | 0.433 [0.403, 0.471] | 0.43 [0.397, 0.496] |
| channel correlation near 100 um, CAR | 0.112 [0.0881, 0.281] | 0.13 [0.0506, 0.374] | 0.112 [0.109, 0.12] | 0.117 [0.113, 0.122] | 0.125 [0.115, 0.129] |
| channel correlation near 300 um, no CAR | 0.21 [0.135, 0.513] | 0.314 [0.0585, 0.962] | 0.145 [0.0264, 0.578] | 0.145 [0.0269, 0.559] | 0.0918 [0.0288, 0.488] |
| noise PSD ratio, lowest to highest band | 11.1 [5.32, 25.1] | 14.6 [6.69, 92.2] | 15.7 [14.5, 18.6] | 16.6 [14.9, 20] | 15.2 [12.7, 19.3] |

## Shared rate covariance by distance along the probe

Covariance of relative rates in 20 ms bins at lag 0, 0.1 s and 0.4 s.

| distance from (um) | held_out_mice | calibration_mice | ibl_v2 | ibl_v3 |
|---|---|---|---|---|
| 0 | 0.300 / 0.083 / 0.029 | 0.444 / 0.097 / 0.046 | 0.192 / 0.154 / 0.081 | 0.462 / 0.100 / 0.022 |
| 40 | 0.247 / 0.080 / 0.038 | 0.333 / 0.083 / 0.041 | 0.202 / 0.160 / 0.067 | 0.331 / 0.077 / 0.016 |
| 100 | 0.198 / 0.077 / 0.029 | 0.238 / 0.068 / 0.031 | 0.219 / 0.173 / 0.070 | 0.329 / 0.103 / 0.015 |
| 200 | 0.119 / 0.056 / 0.019 | 0.172 / 0.062 / 0.027 | 0.181 / 0.145 / 0.050 | 0.207 / 0.081 / 0.017 |
| 400 | 0.073 / 0.042 / 0.017 | 0.111 / 0.049 / 0.020 | 0.117 / 0.086 / 0.021 | 0.120 / 0.061 / 0.011 |
| 800 | 0.040 / 0.029 / 0.008 | 0.061 / 0.034 / 0.011 | 0.104 / 0.076 / 0.010 | 0.067 / 0.043 / 0.009 |
| 1600 | 0.019 / 0.021 / 0.011 | 0.040 / 0.025 / 0.009 | 0.090 / 0.067 / 0.016 | 0.043 / 0.031 / 0.007 |

## Answers

```json
{
 "mean_distance": {
  "ibl_v1": 0.3760849047792621,
  "ibl_v2": 0.25759353764723275,
  "ibl_v3": 0.22012570077860882,
  "calibration_mice": 0.18957538501696103
 },
 "n_statistics": 18,
 "ibl_v3_closer_than_ibl_v2": 13,
 "verdict_counts_ibl_v3": {
  "close": 5,
  "mismatch": 2,
  "within mouse-to-mouse range": 11
 },
 "real_against_real_quantiles_5_50_95": [
  0.1164320477766687,
  0.16336583299075774,
  0.24276831479288813
 ],
 "share_of_real_draws_farther_than_ibl_v3": 0.105,
 "covariance_mean_absolute_error": {
  "calibration_mice": 0.01225530115127133,
  "ibl_v2": 0.04051076310447836,
  "ibl_v3": 0.019989349619080127
 },
 "ibl_v3_minus_ibl_v2_interval": [
  -0.06062762725697149,
  0.004342801060434939
 ]
}
```
