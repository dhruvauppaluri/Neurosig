# Footprint study on calibration mice

Command: `python -m simfactory.calibrate.footprint_study`. 1108 good units with a usable footprint (1122 good units in 12 calibration insertions). The validation and locked splits were not read.

## In plain words

- The single exponential leaves a residual of 0.113 [0.070, 0.211] (median and 16-84 %) of the footprint norm. Mean-template noise is not stored; if a template averages at least 100 spikes, the raw AP noise (about 17 uV median MAD in the calibration chunks) gives at most about 1.7 uV, against a residual of roughly 3 % of the peak (about 3 uV at 100 uV). So most of the residual is structure, not noise.
- The residual is weakly smooth. Neighbouring channels 25 to 45 um apart correlate by about 0.07, and the correlation is near zero beyond 45 um. So the misfit is mostly a short-range irregularity, not a large-scale tilt.
- Lateral and axial lengths are the same on average (lateral scale 0.96 [0.64, 1.32]). An anisotropic fit improves the residual only slightly, so anisotropy is not modelled.
- Trough width grows with distance from the peak channel: +0.0196 [-0.0137, +0.0476] ms per 100 um (median and 16-84 %). This is about 25 % of the unit's own sigma per 100 um.
- Trough time changes with distance on both sides of the peak, faster above it: +0.45 [-0.95, +2.09] ms/mm above and -0.30 [-2.21, +0.83] ms/mm below. The priors use one symmetric value.
- Narrow units are 26.4 % by the trough-to-peak threshold of 0.35 ms in this study.

## Residual against distance from the fitted source

RMS of (amplitude - model) / peak amplitude, per unit, median over units.

| distance | RMS residual |
|---|---|
| 0-20 um | 0.012 [0.001, 0.049] |
| 20-40 um | 0.036 [0.013, 0.083] |
| 40-60 um | 0.038 [0.018, 0.082] |
| 60-100 um | 0.025 [0.012, 0.057] |
| 100-200 um | 0.016 [0.009, 0.037] |

## Spatial smoothness of residuals

Semivariance (0 = identical neighbours, about 1 = unrelated) and mean pairwise correlation, by distance.

| distance | semivariance | pair correlation |
|---|---|---|
| 0-25 um | n/a | n/a |
| 25-45 um | 0.992 [0.774, 1.172] | +0.065 [-0.082, +0.266] |
| 45-70 um | 1.175 [0.993, 1.313] | -0.043 [-0.168, +0.110] |
| 70-110 um | 1.300 [1.137, 1.417] | -0.049 [-0.163, +0.039] |
| 110-200 um | 1.157 [1.063, 1.268] | -0.048 [-0.204, +0.018] |

## Other measures

| measure | median [16-84 %] | units |
|---|---|---|
| kx_lateral_scale | 0.9642 [0.6401, 1.317] | 1108 |
| anisotropy_residual_gain | 0.006908 [0.0005451, 0.03355] | 1108 |
| prop_above_ms_per_mm | 0.4453 [-0.9466, 2.087] | 383 |
| prop_below_ms_per_mm | -0.3026 [-2.212, 0.8333] | 312 |
| sigma_slope_ms_per_100um | 0.01958 [-0.01375, 0.04765] | 858 |
| sigma_relative_slope_per_100um | 0.2512 [-0.1648, 0.5998] | 858 |
| trough_ms | 0.07336 [0.05085, 0.0949] | 1108 |
| peak_to_trough_ms | 0.5 [0.2333, 0.6667] | 1108 |
| length_um | 19.14 [12.45, 27.34] | 1108 |

## Command and counts

`python -m simfactory.calibrate.footprint_study`

Units: 1122 calibration units, 12 insertions, footprint usable on 1108 (peak amplitude >= 20 uV).
