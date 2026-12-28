# Brain Factory: movement structure of the simulator vs reference motor data

Scope: software validation only. Real data are used to check structure; they are not used to fit or change any prior, waveform or noise model. Monkey data (MC_Maze_Small, Area2_Bump) never enter a generator. The IBL real sessions are mouse calibration and validation insertions (none locked). Priors: `placeholder` (the first set, kept for comparison) and `ibl_v1` digest `c6b68ad00b9d21ce` (ibl-v1.2, frozen by the coordinator; it was calibrated on the calibration mice, so only the validation-split IBL group is an independent check).

Command: `OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/user/Neurosig data/calib-venv/bin/python -m simfactory.calibrate.nlb` (then `--dimensionality-null-only`, then `--render-only`). Synthetic: 300 s, density_scale 5, seeds 1-5, `generate_session` only (no rendering). Matched: 60 units per input (the smallest input), first 240 s, 0.05 s bins, 5 unit-subsample draws per input.

## Plain-language reading

- **What matches.** Unit rates are in the real range (placeholder synthetic about 6 Hz, MC 3.2 Hz, IBL 2 to 10 Hz; `ibl_v1` rates were not measured). The synthetic wheel mode decodes above its shift null under both prior sets. With `ibl_v1` the peri-movement modulated fraction of the synthetic wheel (0.48) is in the range of the real IBL sessions (0.43 calibration, 0.31 validation), where the placeholder gave 0.05.
- **What does not match.** (1) Decoding in the synthetic reach and paw modes is not above zero: reach decode R2 is -0.13 with a shift-null median of -0.18, and paw is below its null with `ibl_v1` (R2 -0.41 against -0.23). (2) The synthetic `ibl_v1` wheel overshoots: decode minus null is +0.38 against +0.21 to +0.26 real, peak-velocity gain is 0.44 against 0.28 to 0.31 real, and one seed reaches R2 0.66. (3) Preparatory modulation is almost absent in the synthetic reach mode (0.05 with `ibl_v1`, 0.01 placeholder) against 0.32 in MC_Maze. (4) Preparatory and movement tuning are correlated in synthetic reach (0.59 with `ibl_v1`, 0.37 placeholder) against 0.10 in MC_Maze: the contract's only target-related drive is the left/right stimulus gain, which is reused for the movement direction, so the two tuning vectors share a pattern. (5) The paw best lag is negative in four of five `ibl_v1` seeds (mean -0.11 s). Both prior sets give neurons a mean lead of +0.05 s with the same sign convention. A likely reason for the late lag, not tested here: signed movement direction is carried mostly by the choice gain (SD 0.37 against 0.1 for direction), and the choice drive builds during the movement and decays after it. Real MC leads by +0.17 s; real IBL sessions sit near zero.
- **What the monkey reference can and cannot say.** It can say that a reaching population in M1/PMd has a preparatory epoch with a substantial tuned fraction, that its preparatory and movement tuning are close to uncorrelated, and that its velocity code leads hand movement by about 0.17 s. It cannot say anything about mouse populations, brain-wide coverage, or whether a mouse prior is right; Area2 has no preparatory epoch (go cue 1 ms after target onset) and only 24 movement trials in 240 s.
- **Participation ratio is not a discriminator.** Against a direction-label shuffle (20 shuffles), MC sits just above its null range (24.4 against a 5-95% range of 20.0 to 22.8), Area2 sits below its null (22.3 against 23.4 to 26.1), and the synthetic sets sit within or close to their nulls. It is not headlined.
- **Decode R2 is judged against the shift null.** The null R2 is negative (about -0.2) because the ridge uses 540 features on 60 units; a value of zero is not chance. The comparison that matters is decode R2 minus the null median (table below).

## Headline numbers (group means over inputs; decode minus null is the comparison)

| group | n | decode R2 | shift-null median | decode minus null | peak gain | move frac | best lag (s) |
|---|---|---|---|---|---|---|---|
| MC_Maze (monkey, reach) | 1 | 0.264 | -0.176 | +0.44 | 0.43 | 0.61 | +0.17 |
| Area2_Bump (monkey, reach with bumps) | 1 | 0.597 | -0.173 | +0.77 | 0.63 | 0.36 | 0.00 |
| IBL real, calibration split | 11 | 0.026 | -0.236 | +0.26 | 0.31 | 0.43 | -0.01 |
| IBL real, validation split | 6 | 0.001 | -0.209 | +0.21 | 0.28 | 0.31 | -0.03 |
| synthetic wheel, ibl_v1 | 5 | 0.172 | -0.211 | +0.38 | 0.44 | 0.48 | -0.08 |
| synthetic wheel, placeholder | 5 | -0.087 | -0.172 | +0.09 | 0.13 | 0.05 | -0.04 |
| synthetic reach, ibl_v1 | 5 | -0.127 | -0.180 | +0.05 | 0.25 | 0.42 | -0.04 |
| synthetic reach, placeholder | 5 | -0.148 | -0.164 | +0.02 | 0.13 | 0.06 | +0.02 |
| synthetic paw, ibl_v1 | 5 | -0.413 | -0.226 | -0.19 | 0.38 | 0.30 | -0.11 |
| synthetic paw, placeholder | 5 | -0.129 | -0.165 | +0.04 | 0.16 | 0.06 | -0.03 |

Limits. IBL: 17 insertions in the calibration and validation splits were loaded (one, f142d2c6, has no clusters metrics table and was skipped). Area2 and MC are single sessions. Synthetic groups are five seeds. Spread across seeds and unit-subsample draws is in the JSON; the tables below show per-input values.


<!-- BEGIN GENERATED TABLES -->

### Datasets

| dataset | group | species | recording | area | task | behaviour | units (full -> matched) | trials (prep / move) |
|---|---|---|---|---|---|---|---|---|
| MC_Maze_Small | monkey_nlb | rhesus macaque (monkey Jenkins) | Utah array, spiking units | M1 / PMd (units as provided in the NLB file, incl. heldout flag ignored) | delayed reaching in mazes (target_on -> go cue -> move onset) | hand position and velocity (2-D, cm, 1 kHz) | 142 -> 60 | 79 / 82 |
| Area2_Bump | monkey_dandi | rhesus macaque (monkey Han) | Utah array, spiking units | area 2 (somatosensory cortex) | centre-out reaching with mechanical bumps during the centre hold (active-passive) | hand position and velocity (2-D, cm, 1 kHz) | 65 -> 60 | 0 / 24 |
| IBL 00c425fd | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 88 -> 60 | 0 / 50 |
| IBL 07abb39b | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 83 -> 60 | 0 / 62 |
| IBL 22609d51 | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 156 -> 60 | 0 / 65 |
| IBL 24149f5c | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 60 -> 60 | 0 / 64 |
| IBL 4431f9fd | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 72 -> 60 | 0 / 49 |
| IBL 5a2f99aa | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 105 -> 60 | 0 / 63 |
| IBL 5bfcf68f | ibl_real [validation split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 60 -> 60 | 2 / 16 |
| IBL 6358854e | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 202 -> 60 | 0 / 64 |
| IBL 68f5f1e4 | ibl_real [validation split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 73 -> 60 | 0 / 60 |
| IBL 6a22a5b4 | ibl_real [validation split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 113 -> 60 | 0 / 63 |
| IBL 8ac7e5d5 | ibl_real [validation split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 99 -> 60 | 0 / 50 |
| IBL 8f2e16c4 | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 109 -> 60 | 0 / 64 |
| IBL a5f2ec22 | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 86 -> 60 | 0 / 57 |
| IBL a6fe3779 | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 87 -> 60 | 0 / 64 |
| IBL dab512bd | ibl_real [validation split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 83 -> 60 | 0 / 50 |
| IBL eb7e9f3f | ibl_real [validation split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 154 -> 60 | 0 / 51 |
| IBL f211d54e | ibl_real [calibration split] | mouse (IBL) | Neuropixels 1.0, KS2 sorter | brain-wide (Beryl regions of the calibration insertion) | IBL two-alternative visual choice (stimulus -> wheel response) | wheel velocity (rad/s, 1-D) | 90 -> 60 | 0 / 47 |
| synthetic reach seed 1 [placeholder] | synthetic_reach [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 112 -> 60 | 72 / 72 |
| synthetic reach seed 2 [placeholder] | synthetic_reach [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 97 -> 60 | 72 / 72 |
| synthetic reach seed 3 [placeholder] | synthetic_reach [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 125 -> 60 | 69 / 69 |
| synthetic reach seed 4 [placeholder] | synthetic_reach [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 81 -> 60 | 71 / 71 |
| synthetic reach seed 5 [placeholder] | synthetic_reach [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 102 -> 60 | 71 / 71 |
| synthetic ibl_wheel seed 1 [placeholder] | synthetic_ibl_wheel [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 112 -> 60 | 0 / 75 |
| synthetic ibl_wheel seed 2 [placeholder] | synthetic_ibl_wheel [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 97 -> 60 | 0 / 78 |
| synthetic ibl_wheel seed 3 [placeholder] | synthetic_ibl_wheel [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 125 -> 60 | 0 / 76 |
| synthetic ibl_wheel seed 4 [placeholder] | synthetic_ibl_wheel [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 81 -> 60 | 0 / 73 |
| synthetic ibl_wheel seed 5 [placeholder] | synthetic_ibl_wheel [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 102 -> 60 | 0 / 75 |
| synthetic paw seed 1 [placeholder] | synthetic_paw [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 112 -> 60 | 0 / 75 |
| synthetic paw seed 2 [placeholder] | synthetic_paw [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 97 -> 60 | 0 / 78 |
| synthetic paw seed 3 [placeholder] | synthetic_paw [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 125 -> 60 | 0 / 76 |
| synthetic paw seed 4 [placeholder] | synthetic_paw [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 81 -> 60 | 0 / 73 |
| synthetic paw seed 5 [placeholder] | synthetic_paw [placeholder] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 102 -> 60 | 0 / 75 |
| synthetic reach seed 1 [ibl_v1] | synthetic_reach [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 126 -> 60 | 54 / 54 |
| synthetic reach seed 2 [ibl_v1] | synthetic_reach [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 106 -> 60 | 54 / 54 |
| synthetic reach seed 3 [ibl_v1] | synthetic_reach [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 201 -> 60 | 51 / 51 |
| synthetic reach seed 4 [ibl_v1] | synthetic_reach [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 145 -> 60 | 54 / 54 |
| synthetic reach seed 5 [ibl_v1] | synthetic_reach [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | reach | paw/hand 2-D velocity | 190 -> 60 | 55 / 55 |
| synthetic ibl_wheel seed 1 [ibl_v1] | synthetic_ibl_wheel [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 126 -> 60 | 0 / 55 |
| synthetic ibl_wheel seed 2 [ibl_v1] | synthetic_ibl_wheel [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 106 -> 60 | 0 / 55 |
| synthetic ibl_wheel seed 3 [ibl_v1] | synthetic_ibl_wheel [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 201 -> 60 | 0 / 55 |
| synthetic ibl_wheel seed 4 [ibl_v1] | synthetic_ibl_wheel [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 145 -> 60 | 0 / 53 |
| synthetic ibl_wheel seed 5 [ibl_v1] | synthetic_ibl_wheel [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | ibl_wheel | wheel velocity (rad/s, 1-D) | 190 -> 60 | 0 / 55 |
| synthetic paw seed 1 [ibl_v1] | synthetic_paw [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 126 -> 60 | 0 / 55 |
| synthetic paw seed 2 [ibl_v1] | synthetic_paw [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 106 -> 60 | 0 / 55 |
| synthetic paw seed 3 [ibl_v1] | synthetic_paw [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 201 -> 60 | 0 / 55 |
| synthetic paw seed 4 [ibl_v1] | synthetic_paw [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 145 -> 60 | 0 / 53 |
| synthetic paw seed 5 [ibl_v1] | synthetic_paw [ibl_v1] | mouse (simulated) | simulated Neuropixels-like units | simulated regions (placement from priors) | paw | paw/hand 2-D velocity | 190 -> 60 | 0 / 55 |

### Group summaries (mean over inputs; sd across inputs; matched units and 240 s)

| group | n | best lag (s) | best R2 (lag) | decode R2 | null R2 median | null R2 p95 | peak gain | prep frac | move frac | prep-move tuning r | PR | top-10 var |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ibl_real [calibration split] | 11 | -0.006 ± 0.137 | 0.111 ± 0.106 | 0.026 ± 0.234 | -0.236 ± 0.150 | -0.160 ± 0.043 | 0.314 ± 0.122 | n/a | 0.430 ± 0.151 | n/a | n/a | n/a |
| ibl_real [validation split] | 6 | -0.025 ± 0.089 | 0.071 ± 0.067 | 0.001 ± 0.125 | -0.209 ± 0.028 | -0.157 ± 0.018 | 0.281 ± 0.091 | 0.000 | 0.313 ± 0.186 | n/a | n/a | n/a |
| monkey_dandi | 1 | 0.000 | 0.268 | 0.597 | -0.173 | -0.147 | 0.626 | n/a | 0.363 | n/a | 21.9 | 0.532 |
| monkey_nlb | 1 | 0.170 | 0.113 | 0.264 | -0.176 | -0.150 | 0.428 | 0.317 | 0.607 | 0.095 | 24.6 | 0.512 |
| synthetic_ibl_wheel [ibl_v1] | 5 | -0.078 ± 0.081 | 0.140 ± 0.210 | 0.172 ± 0.300 | -0.211 ± 0.030 | -0.158 ± 0.018 | 0.438 ± 0.243 | n/a | 0.484 ± 0.152 | n/a | n/a | n/a |
| synthetic_ibl_wheel [placeholder] | 5 | -0.040 ± 0.070 | -0.003 ± 0.007 | -0.087 ± 0.027 | -0.172 ± 0.004 | -0.138 ± 0.008 | 0.125 ± 0.022 | n/a | 0.045 ± 0.047 | n/a | n/a | n/a |
| synthetic_paw [ibl_v1] | 5 | -0.106 ± 0.122 | -0.001 ± 0.026 | -0.413 ± 0.326 | -0.226 ± 0.101 | -0.178 ± 0.050 | 0.376 ± 0.126 | n/a | 0.295 ± 0.107 | n/a | 11.9 ± 5.4 | 0.663 ± 0.080 |
| synthetic_paw [placeholder] | 5 | -0.034 ± 0.038 | -0.007 ± 0.004 | -0.129 ± 0.019 | -0.165 ± 0.002 | -0.142 ± 0.001 | 0.160 ± 0.012 | n/a | 0.058 ± 0.063 | n/a | 24.2 ± 3.2 | 0.549 ± 0.050 |
| synthetic_reach [ibl_v1] | 5 | -0.038 ± 0.073 | 0.013 ± 0.033 | -0.127 ± 0.022 | -0.180 ± 0.013 | -0.152 ± 0.006 | 0.246 ± 0.112 | 0.049 ± 0.029 | 0.422 ± 0.139 | 0.585 ± 0.106 | 15.8 ± 8.1 | 0.582 ± 0.111 |
| synthetic_reach [placeholder] | 5 | 0.016 ± 0.238 | -0.011 ± 0.001 | -0.148 ± 0.025 | -0.164 ± 0.003 | -0.142 ± 0.002 | 0.131 ± 0.007 | 0.006 ± 0.013 | 0.058 ± 0.069 | 0.366 ± 0.129 | 33.7 ± 3.6 | 0.436 ± 0.040 |

### Per input (mean over subsample draws; sd in brackets)

| input | decode R2 | decode p | peak gain | best lag (s) | prep frac | move frac | prep-move r | PR |
|---|---|---|---|---|---|---|---|---|
| MC_Maze_Small | 0.264 (0.024) | 0.048 | 0.428 (0.023) | 0.170 (0.027) | 0.317 (0.067) | 0.607 (0.070) | 0.095 (0.023) | 24.6 (1.6) |
| Area2_Bump | 0.597 (0.013) | 0.048 | 0.626 (0.007) | 0.000 (0.000) | n/a (n/a) | 0.363 (0.032) | n/a (n/a) | 21.9 (0.7) |
| IBL 00c425fd | -0.478 (0.395) | 0.324 | 0.326 (0.110) | 0.050 (0.252) | n/a (n/a) | 0.187 (0.027) | n/a (n/a) | n/a (n/a) |
| IBL 07abb39b | 0.139 (0.073) | 0.048 | 0.385 (0.020) | 0.110 (0.022) | n/a (n/a) | 0.680 (0.032) | n/a (n/a) | n/a (n/a) |
| IBL 22609d51 | -0.032 (0.026) | 0.048 | 0.228 (0.037) | -0.030 (0.152) | n/a (n/a) | 0.363 (0.071) | n/a (n/a) | n/a (n/a) |
| IBL 24149f5c | -0.087 (0.000) | 0.048 | 0.139 (0.000) | -0.400 (0.000) | n/a (n/a) | 0.263 (0.018) | n/a (n/a) | n/a (n/a) |
| IBL 4431f9fd | 0.174 (0.047) | 0.048 | 0.336 (0.016) | 0.000 (0.000) | n/a (n/a) | 0.430 (0.046) | n/a (n/a) | n/a (n/a) |
| IBL 5a2f99aa | 0.142 (0.040) | 0.048 | 0.333 (0.029) | 0.070 (0.045) | n/a (n/a) | 0.527 (0.055) | n/a (n/a) | n/a (n/a) |
| IBL 5bfcf68f | -0.181 (0.000) | 0.305 | 0.161 (0.000) | 0.050 (0.000) | 0.000 (0.000) | 0.000 (0.000) | n/a (n/a) | n/a (n/a) |
| IBL 6358854e | 0.174 (0.043) | 0.048 | 0.400 (0.038) | 0.070 (0.027) | n/a (n/a) | 0.387 (0.025) | n/a (n/a) | n/a (n/a) |
| IBL 68f5f1e4 | -0.062 (0.050) | 0.048 | 0.404 (0.014) | 0.050 (0.000) | n/a (n/a) | 0.353 (0.014) | n/a (n/a) | n/a (n/a) |
| IBL 6a22a5b4 | -0.055 (0.040) | 0.048 | 0.224 (0.015) | -0.190 (0.160) | n/a (n/a) | 0.480 (0.052) | n/a (n/a) | n/a (n/a) |
| IBL 8ac7e5d5 | 0.141 (0.029) | 0.048 | 0.293 (0.025) | -0.040 (0.022) | n/a (n/a) | 0.500 (0.050) | n/a (n/a) | n/a (n/a) |
| IBL 8f2e16c4 | -0.230 (0.023) | 0.914 | 0.184 (0.013) | -0.010 (0.222) | n/a (n/a) | 0.517 (0.020) | n/a (n/a) | n/a (n/a) |
| IBL a5f2ec22 | -0.065 (0.022) | 0.048 | 0.174 (0.028) | 0.050 (0.177) | n/a (n/a) | 0.643 (0.032) | n/a (n/a) | n/a (n/a) |
| IBL a6fe3779 | 0.357 (0.040) | 0.048 | 0.546 (0.028) | 0.030 (0.027) | n/a (n/a) | 0.333 (0.026) | n/a (n/a) | n/a (n/a) |
| IBL dab512bd | 0.031 (0.043) | 0.048 | 0.240 (0.021) | -0.020 (0.027) | n/a (n/a) | 0.330 (0.064) | n/a (n/a) | n/a (n/a) |
| IBL eb7e9f3f | 0.132 (0.144) | 0.048 | 0.363 (0.055) | 0.000 (0.071) | n/a (n/a) | 0.213 (0.043) | n/a (n/a) | n/a (n/a) |
| IBL f211d54e | 0.188 (0.059) | 0.048 | 0.400 (0.063) | -0.010 (0.022) | n/a (n/a) | 0.397 (0.046) | n/a (n/a) | n/a (n/a) |
| synthetic reach seed 1 [placeholder] | -0.118 (0.017) | 0.048 | 0.141 (0.009) | 0.020 (0.135) | 0.000 (0.000) | 0.163 (0.049) | 0.325 (0.036) | 29.0 (0.9) |
| synthetic reach seed 2 [placeholder] | -0.130 (0.007) | 0.067 | 0.131 (0.006) | 0.090 (0.243) | 0.000 (0.000) | 0.040 (0.038) | 0.495 (0.057) | 30.7 (1.0) |
| synthetic reach seed 3 [placeholder] | -0.152 (0.011) | 0.343 | 0.128 (0.009) | -0.170 (0.091) | 0.000 (0.000) | 0.087 (0.034) | 0.333 (0.139) | 35.7 (0.4) |
| synthetic reach seed 4 [placeholder] | -0.163 (0.005) | 0.467 | 0.133 (0.006) | -0.230 (0.097) | 0.000 (0.000) | 0.000 (0.000) | 0.491 (0.208) | 36.2 (0.5) |
| synthetic reach seed 5 [placeholder] | -0.178 (0.014) | 0.800 | 0.123 (0.005) | 0.370 (0.027) | 0.030 (0.030) | 0.000 (0.000) | 0.188 (0.110) | 37.0 (0.5) |
| synthetic ibl_wheel seed 1 [placeholder] | -0.075 (0.033) | 0.057 | 0.160 (0.017) | -0.090 (0.022) | n/a (n/a) | 0.107 (0.035) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 2 [placeholder] | -0.059 (0.009) | 0.048 | 0.121 (0.009) | 0.000 (0.000) | n/a (n/a) | 0.043 (0.032) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 3 [placeholder] | -0.125 (0.038) | 0.114 | 0.116 (0.012) | -0.060 (0.055) | n/a (n/a) | 0.073 (0.019) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 4 [placeholder] | -0.104 (0.007) | 0.057 | 0.102 (0.005) | -0.110 (0.022) | n/a (n/a) | 0.000 (0.000) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 5 [placeholder] | -0.073 (0.031) | 0.048 | 0.127 (0.009) | 0.060 (0.022) | n/a (n/a) | 0.000 (0.000) | n/a (n/a) | n/a (n/a) |
| synthetic paw seed 1 [placeholder] | -0.148 (0.031) | 0.371 | 0.179 (0.012) | 0.010 (0.219) | n/a (n/a) | 0.160 (0.040) | n/a (n/a) | 19.3 (0.6) |
| synthetic paw seed 2 [placeholder] | -0.099 (0.019) | 0.048 | 0.156 (0.007) | 0.000 (0.000) | n/a (n/a) | 0.057 (0.043) | n/a (n/a) | 23.8 (0.8) |
| synthetic paw seed 3 [placeholder] | -0.133 (0.026) | 0.171 | 0.159 (0.004) | -0.050 (0.071) | n/a (n/a) | 0.063 (0.051) | n/a (n/a) | 26.5 (1.0) |
| synthetic paw seed 4 [placeholder] | -0.124 (0.012) | 0.067 | 0.157 (0.005) | -0.050 (0.000) | n/a (n/a) | 0.000 (0.000) | n/a (n/a) | 27.4 (0.4) |
| synthetic paw seed 5 [placeholder] | -0.142 (0.009) | 0.152 | 0.147 (0.008) | -0.080 (0.135) | n/a (n/a) | 0.010 (0.022) | n/a (n/a) | 24.1 (0.7) |
| synthetic reach seed 1 [ibl_v1] | -0.111 (0.039) | 0.086 | 0.199 (0.016) | 0.030 (0.057) | 0.063 (0.043) | 0.360 (0.043) | 0.699 (0.056) | 20.8 (2.5) |
| synthetic reach seed 2 [ibl_v1] | -0.103 (0.024) | 0.048 | 0.227 (0.013) | -0.100 (0.079) | 0.063 (0.025) | 0.417 (0.029) | 0.687 (0.053) | 11.4 (2.0) |
| synthetic reach seed 3 [ibl_v1] | -0.141 (0.079) | 0.371 | 0.438 (0.022) | -0.100 (0.061) | 0.070 (0.065) | 0.600 (0.047) | 0.488 (0.037) | 6.0 (0.8) |
| synthetic reach seed 4 [ibl_v1] | -0.122 (0.018) | 0.057 | 0.221 (0.038) | -0.070 (0.076) | 0.047 (0.036) | 0.500 (0.039) | 0.576 (0.033) | 14.3 (3.3) |
| synthetic reach seed 5 [ibl_v1] | -0.158 (0.030) | 0.390 | 0.144 (0.009) | 0.050 (0.304) | 0.000 (0.000) | 0.233 (0.035) | 0.476 (0.062) | 26.7 (2.9) |
| synthetic ibl_wheel seed 1 [ibl_v1] | 0.172 (0.050) | 0.048 | 0.392 (0.059) | 0.000 (0.035) | n/a (n/a) | 0.417 (0.073) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 2 [ibl_v1] | 0.139 (0.054) | 0.048 | 0.382 (0.025) | -0.090 (0.108) | n/a (n/a) | 0.480 (0.055) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 3 [ibl_v1] | 0.657 (0.073) | 0.048 | 0.852 (0.013) | 0.010 (0.022) | n/a (n/a) | 0.697 (0.072) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 4 [ibl_v1] | 0.052 (0.116) | 0.048 | 0.356 (0.037) | -0.140 (0.055) | n/a (n/a) | 0.540 (0.070) | n/a (n/a) | n/a (n/a) |
| synthetic ibl_wheel seed 5 [ibl_v1] | -0.159 (0.048) | 0.248 | 0.209 (0.027) | -0.170 (0.057) | n/a (n/a) | 0.287 (0.072) | n/a (n/a) | n/a (n/a) |
| synthetic paw seed 1 [ibl_v1] | -0.323 (0.092) | 0.990 | 0.340 (0.042) | -0.240 (0.219) | n/a (n/a) | 0.233 (0.085) | n/a (n/a) | 16.0 (1.0) |
| synthetic paw seed 2 [ibl_v1] | -0.268 (0.027) | 0.990 | 0.366 (0.032) | -0.140 (0.082) | n/a (n/a) | 0.360 (0.040) | n/a (n/a) | 8.4 (0.4) |
| synthetic paw seed 3 [ibl_v1] | -0.993 (0.454) | 0.914 | 0.583 (0.064) | -0.150 (0.035) | n/a (n/a) | 0.403 (0.084) | n/a (n/a) | 5.8 (0.8) |
| synthetic paw seed 4 [ibl_v1] | -0.248 (0.019) | 0.990 | 0.353 (0.025) | -0.090 (0.251) | n/a (n/a) | 0.337 (0.099) | n/a (n/a) | 10.4 (1.0) |
| synthetic paw seed 5 [ibl_v1] | -0.231 (0.029) | 0.990 | 0.237 (0.014) | 0.090 (0.284) | n/a (n/a) | 0.140 (0.035) | n/a (n/a) | 18.9 (1.2) |

### Participation ratio against a direction-label shuffle (20 shuffles, 60 units, 240 s)

| input | PR (real) | PR null median | null p05-p95 | real minus null median |
|---|---|---|---|---|
| Area2_Bump | 22.3 | 24.9 | 23.4-26.1 | -2.6 |
| MC_Maze_Small | 24.4 | 21.6 | 20.0-22.8 | 2.8 |
| synthetic paw seed 1 [ibl_v1] | 16.5 | 15.6 | 9.3-18.1 | 0.8 |
| synthetic paw seed 1 [placeholder] | 19.1 | 21.6 | 19.3-22.5 | -2.5 |
| synthetic paw seed 2 [ibl_v1] | 8.1 | 11.0 | 8.3-12.9 | -2.9 |
| synthetic paw seed 2 [placeholder] | 22.7 | 24.3 | 22.7-24.9 | -1.6 |
| synthetic paw seed 3 [ibl_v1] | 6.2 | 9.2 | 8.2-10.9 | -3.0 |
| synthetic paw seed 3 [placeholder] | 26.2 | 26.5 | 25.7-27.8 | -0.3 |
| synthetic paw seed 4 [ibl_v1] | 11.0 | 16.7 | 12.9-18.1 | -5.7 |
| synthetic paw seed 4 [placeholder] | 27.3 | 27.7 | 27.0-28.8 | -0.4 |
| synthetic paw seed 5 [ibl_v1] | 19.1 | 23.8 | 21.7-25.1 | -4.7 |
| synthetic paw seed 5 [placeholder] | 23.1 | 24.1 | 22.8-25.0 | -1.0 |
| synthetic reach seed 1 [ibl_v1] | 18.5 | 17.7 | 16.8-18.7 | 0.8 |
| synthetic reach seed 1 [placeholder] | 28.5 | 28.6 | 27.8-31.9 | -0.1 |
| synthetic reach seed 2 [ibl_v1] | 10.4 | 9.9 | 9.3-10.7 | 0.5 |
| synthetic reach seed 2 [placeholder] | 31.8 | 30.8 | 29.4-32.3 | 0.9 |
| synthetic reach seed 3 [ibl_v1] | 7.3 | 6.2 | 6.0-6.7 | 1.1 |
| synthetic reach seed 3 [placeholder] | 36.2 | 36.7 | 36.1-37.5 | -0.5 |
| synthetic reach seed 4 [ibl_v1] | 13.6 | 13.3 | 12.6-14.0 | 0.3 |
| synthetic reach seed 4 [placeholder] | 36.4 | 35.4 | 33.8-36.4 | 0.9 |
| synthetic reach seed 5 [ibl_v1] | 26.5 | 25.0 | 23.1-26.6 | 1.5 |
| synthetic reach seed 5 [placeholder] | 36.6 | 37.3 | 36.3-38.0 | -0.7 |

<!-- END GENERATED TABLES -->