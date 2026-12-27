# Latent-dynamics comparison (Brain Factory, real IBL held-out sessions)

Status: software analysis. Numbers come from `reports/simfactory/dynamics.json`, written by `simfactory/dynamics/compare.py` and `report.py`. Validation = 6 insertions, never used for any choice. Calibration = 12 insertions, used for hyperparameters and priors.

## Scope and deviations

* Windows are 300 s (600-900 s session clock) for all 18 insertions, not 900 s. Each analysed span is the trial-containing part of the window (about 250 s), so no subsampling was needed.
* Good units: label == 1 and rate >= 0.5 Hz (metrics table, session rate). All fits use every such unit (cap 120, not reached in this selection). One insertion (f142d2c6) has no metrics file; its label and rate come from `clusters.pqt` (same source as the calibration extractor). Unit ids beyond the per-cluster arrays are dropped, as the extractor does (one insertion, 00c425fd).
* 20 ms bins. Spike history is therefore a discrete-time Poisson approximation: refractoriness and bursts shorter than one bin are not represented. Synthetic spike times are jittered uniformly inside each bin; ISI and burst statistics are compared against real spikes binned and jittered the same way.
* Disclosure: during code development one validation insertion (8ac7e5d5) was run once as a smoke test and its scores were printed before the calibration selection. The only changes it prompted were generic: the rate cap in simulation and the line search. No hyperparameter or model choice was made from it.
* Contralateral stimulus side follows the same midline rule as the calibration extractor (reproduced, not re-derived).
* Held-out design: every 4th 10 s block is held out, with 1 s gaps. Held-out units are the odd-indexed units of each insertion; the others are held-in.

## Models

All models are Poisson on 20 ms counts with a log link. Shared covariates: drift (intercept + 60 s Gaussian bumps); task (stimulus L/R, choice, movement onset, feedback kernels on 0-400 ms with 3 raised-cosine bases each; wheel speed and signed velocity at 0, 100, 200 ms neural lead).

* **M1** drift only, independent units.
* **M2** M1 + one global AR(1) factor (every unit loads on it).
* **M3** M1 + global + one AR(1) factor per region with >= 3 units (units load on their own region only).
* **M4** task covariates + drift, no latent; with own-spike history (4 log-spaced bumps, 20-500 ms) for the one-step score only.
* **M4b** M4 + the M3 factors.
* **M5_k** M4 covariates + k dense AR(1) factors shared by all units (linear dynamical system); k in {2, 5, 10}; selected k = M5_k2.

Latent fitting is alternating maximisation of the penalised Poisson likelihood (not EM): (i) per-unit Newton fits given the latent, (ii) MAP latent path given the coefficients under independent stationary AR(1) priors (block-tridiagonal Newton, `solve_banded`), (iii) AR coefficient refreshed from the MAP lag-1 autocorrelation. Three outer iterations. A line search guards every Newton step.

## Hyperparameters (chosen on calibration only)

* Task ridge (M4 co-smoothing, mean bits over 12 calibration insertions): 0.1: 0.0908, 1.0: 0.0978, 10.0: 0.0996, 100.0: 0.0786. Chosen **10.0**.
* Latent loading ridge (M3 and M5_k5 co-smoothing, calibration): 10.0: -0.3538, 30.0: -0.0677, 100.0: 0.0785, 300.0: 0.1153, 1000.0: 0.1068. Chosen **300.0**. Smaller ridge produced loadings of 5-8 and held-out predictions far below the constant rate (see failure modes).
* History ridge fixed at 10 after one check on a calibration insertion (0.1 gave loadings up to 3.3).
* M5 rank k: calibration means M5_k2: 0.1529, M5_k5: 0.1474, M5_k10: 0.1350. Selected M5_k2.
* The grids were widened once: the first selection put the optimum on the edge of both grids (task 10 of {0.1, 1, 10}; latent 100 of {10, 30, 100}). The widened grids selected interior values (task 10 of {0.1, 1, 10, 100}; latent 300 of {10, ..., 1000}), and the results here use those.
* AR time constants are fitted per insertion, not tuned (the fitted values are in the priors).

## Co-smoothing on the 6 validation insertions

Bits per held-out spike relative to a constant rate on the same held-out units and bins. Latent inferred from held-in units only; no held-out spikes used. Mean, SD over insertions, and the number of insertions where the model is above the constant (negative means worse than constant).

| model | mean | SD | min | max | insertions < 0 |
|---|---|---|---|---|---|
| M1 | -0.002 | 0.021 | -0.036 | 0.023 | 3/6 |
| M2 | 0.044 | 0.026 | 0.003 | 0.079 | 0/6 |
| M3 | 0.032 | 0.028 | 0.004 | 0.076 | 0/6 |
| M4 | 0.057 | 0.037 | 0.002 | 0.100 | 0/6 |
| M4b | 0.068 | 0.040 | 0.005 | 0.117 | 0/6 |
| M5_k2 (selected) | 0.083 | 0.043 | 0.005 | 0.124 | 0/6 |
| M5_k5 | 0.083 | 0.054 | -0.014 | 0.149 | 1/6 |
| M5_k10 | 0.064 | 0.048 | -0.008 | 0.122 | 1/6 |

Successive ladder differences (validation, paired by insertion):

| step | mean diff (bits/spike) | SD diff | improved |
|---|---|---|---|
| M1 -> M2 | 0.046 | 0.024 | 6/6 |
| M2 -> M3 | -0.012 | 0.018 | 2/6 |
| M3 -> M4 | 0.024 | 0.027 | 4/6 |
| M4 -> M4b | 0.011 | 0.022 | 4/6 |
| M4b -> M5_k2 | 0.015 | 0.015 | 5/6 |
| M4 -> M5_k2 | 0.026 | 0.016 | 6/6 |
| M3 -> M4b | 0.035 | 0.026 | 6/6 |

## Spike-history one-step prediction (separate scoring, own past spikes allowed)

This is a one-step prediction of the held-out units with their own past counts as inputs. It is not comparable to co-smoothing. The latent is the co-smoothing latent (non-causal over the held-out block).

| model | mean | SD | min | max |
|---|---|---|---|---|
| M4_hist | 0.215 | 0.094 | 0.052 | 0.335 |
| M4b_hist | 0.208 | 0.100 | 0.052 | 0.350 |

## Generative checks (validation, synthetic from each fitted model, same duration and covariates)

Per metric: median over insertions of Wasserstein / real IQR (lower is better) and median KS statistic. Real reference for ISI and burst is real spikes binned and jittered the same way as synthetic.

| model | capped-rate frac | W/IQR rate_hz | W/IQR isi_cv | W/IQR burst_fraction | W/IQR fano_100ms | W/IQR fano_1s | W/IQR pairwise_correlation |
|---|---|---|---|---|---|---|---|
| M1 | 0.0000 | 0.03 | 0.65 | 0.31 | 0.77 | 0.86 | 0.43 |
| M2 | 0.0000 | 0.04 | 0.62 | 0.29 | 0.68 | 0.72 | 0.31 |
| M3 | 0.0010 | 0.04 | 0.49 | 0.28 | 0.66 | 0.62 | 0.34 |
| M4 | 0.0000 | 0.04 | 0.63 | 0.29 | 0.74 | 0.77 | 0.37 |
| M4_hist | 0.2132 | 0.87 | 1.79 | 3.11 | 3.99 | 12.64 | 1.19 |
| M4b | 0.0013 | 0.05 | 0.53 | 0.25 | 0.62 | 0.58 | 0.30 |
| M4b_hist | 0.1779 | 0.73 | 1.62 | 2.54 | 3.91 | 13.04 | 0.93 |
| M5_k10 | 0.0011 | 0.07 | 0.43 | 0.27 | 0.56 | 0.78 | 0.27 |
| M5_k2 | 0.0001 | 0.05 | 0.51 | 0.24 | 0.63 | 0.46 | 0.27 |
| M5_k5 | 0.0007 | 0.06 | 0.48 | 0.25 | 0.53 | 0.68 | 0.27 |

| model | PR synth | PR real | pop-rate tau synth (s) | pop-rate tau real (s) | wheel R2 synth | wheel R2 real |
|---|---|---|---|---|---|---|
| M1 | 79.5 | 76.1 | 0.599 | 0.274 | -0.036 | 0.210 |
| M2 | 78.8 | 76.1 | 2.128 | 0.274 | -0.038 | 0.210 |
| M3 | 78.3 | 76.1 | 1.997 | 0.274 | -0.054 | 0.210 |
| M4 | 79.1 | 76.1 | 0.377 | 0.274 | 0.269 | 0.210 |
| M4_hist | 47.1 | 76.1 | 63.844 | 0.274 | -1.693 | 0.210 |
| M4b | 78.4 | 76.1 | 2.964 | 0.274 | 0.168 | 0.210 |
| M4b_hist | 53.5 | 76.1 | 53.739 | 0.274 | -0.714 | 0.210 |
| M5_k10 | 77.5 | 76.1 | 4.614 | 0.274 | 0.077 | 0.210 |
| M5_k2 | 78.1 | 76.1 | 2.044 | 0.274 | 0.166 | 0.210 |
| M5_k5 | 77.7 | 76.1 | 5.046 | 0.274 | 0.114 | 0.210 |

Capped-rate fraction: share of unit-bins where the simulated expected count exceeded 4 per bin (80 spikes/s); a large value means the generator is unstable (runaway), not that the model is right.

## Priors for the simulator (calibration only)

| section | key | mean over calibration insertions | SD over insertions | n |
|---|---|---|---|---|
| dynamics | global_tau_s | 10.8502 | 4.2594 | 12 |
| dynamics | region_tau_s | 17.0896 | 2.1055 | 12 |
| dynamics | movement_dir_gain_sd | 0.2382 | 0.1135 | 12 |
| dynamics | reward_gain_sd | 0.4478 | 0.2297 | 12 |
| global | global_loading_sd | 0.2028 | 0.0735 | 12 |
| global | region_loading_sd | 0.1603 | 0.0780 | 12 |
| global | stim_gain_sd | 0.1723 | 0.0992 | 12 |
| global | choice_gain_sd | 0.2137 | 0.1465 | 12 |
| global | movement_gain_mean | 0.1808 | 0.2528 | 12 |
| global | movement_gain_sd | 0.8043 | 0.3275 | 12 |
| global | burst_gain_mean | 0.1375 | 0.2155 | 12 |
| global | adapt_gain_mean | -0.0652 | 0.0395 | 12 |

Caveats for the simulator: the AR time constants are fitted, and the region one sits at the 20 s bound in every insertion (the factor is acting as slow drift). Loading and gain SDs are fitted under the selected ridge penalties; the latent-loading ridge (300) shrinks loadings, most for low-rate units, so the SDs are biased low by that shrinkage. The split-half covariance removes noise but not shrinkage.

Gain SDs use split-half covariance (fit on even vs odd 10 s blocks, latent fixed): SD^2 = cov across units of the two halves, which removes the noise variance of a single split. Mapping to the simulator is approximate: stimulus gain is the sum of the contralateral kernel bases, and movement gain the sum of the speed lags. Spike-history gains come from the calibration M4 history fit on 20 ms bins. Not estimated: arousal_tau_s, osc_hz, osc_bandwidth_hz, osc_loading_sd, lick_gain_sd, arousal_gain_sd, movement_lag_s_mean, movement_lag_s_sd, stim_ipsi_gain (not in REGION_KEYS), per-region rate, amplitude, narrow_fraction and units_per_mm keys (not dynamics).

## Compute

| model (mean fit or hist fit seconds, per insertion) | s |
|---|---|
| M1 | 0.48 |
| M2 | 2.30 |
| M3 | 3.21 |
| M4 | 1.75 |
| M4b | 7.16 |
| M5_k2 | 6.32 |
| M5_k5 | 8.16 |
| M5_k10 | 10.32 |
| M4_hist | 2.02 |
| M4b_hist | 7.75 |

Per-insertion wall time (one worker): mean 59.7 s, max 114.2 s. Parameters per unit: M1 7, M2 8, M3 9, M4 28, M4b 30, M5_k2 30, M5_k5 33, M5_k10 38, M4_hist 32, M4b_hist 34 (latent MAP values are per insertion, T x K).

## Failure modes

* M2: negative-vs-constant insertions 0/18; max |loading x latent| 3.7; AR coefficient at the upper bound in 1 insertions.
* M3: negative-vs-constant insertions 0/18; max |loading x latent| 4.6; AR coefficient at the upper bound in 18 insertions.
* M4b: negative-vs-constant insertions 0/18; max |loading x latent| 4.5; AR coefficient at the upper bound in 18 insertions.
* M5_k2: negative-vs-constant insertions 0/18; max |loading x latent| 4.1; AR coefficient at the upper bound in 8 insertions.
* M5_k5: negative-vs-constant insertions 1/18; max |loading x latent| 4.3; AR coefficient at the upper bound in 14 insertions.
* M5_k10: negative-vs-constant insertions 1/18; max |loading x latent| 4.1; AR coefficient at the upper bound in 18 insertions.

## Uncertainty and reading

Spread is over the 6 validation insertions. Paired differences are reported with the count of insertions improved. No p-values are given: 6 insertions cannot support one.

Paired comparison M4 -> M5_k2 (6 of 6 improved) is the most consistent step in the table; see the ladder table.

## Recommendation

**Which model should drive `dynamics.mode`.** The evidence does not support `region_ar1` (M3) or a region-specific latent. M3 is below M2 on 4 of 6 validation insertions, and its region time constant sits at the prior bound. The simulator's `task_glm` (M4b) improves on M4 on only 4 of 6 insertions (+0.011 bits/spike), so it is weak evidence, not a clear win. The most consistent gain is a shared 2-factor latent on the M4 covariates (M5_k2): it beats M4 on 6 of 6 and M4b on 5 of 6, and k = 5 and 10 do not help on average. Recommendation: keep `task_glm` as the mode that carries covariates plus a latent, but replace its region factors with a shared two-factor AR(1) latent. Until that is implemented, `task_glm` should be read as M4b, which the data only weakly support.

**What is still wrong.** (1) Spike-history models (M4_hist, M4b_hist) are good one-step predictors but unstable generators: about 18-21% of simulated unit-bins hit the rate cap, so they must not drive the factory until the history gain is constrained. (2) At 20 ms the sub-bin structure is absent: synthetic ISI CV and 100 ms Fano factor are the worst-matched statistics for every model (Wasserstein/IQR 0.4-0.8), and burst fraction is only partly matched. (3) The latent models have population-rate autocorrelation times of 2-5 s (M2-M5_k10) against 0.27 s in the real data; M1 and M4 without a latent give 0.4-0.6 s. The fitted global time constant (about 11 s) suggests the factor timescale is too slow. (4) The region time constant (about 17 s, at the 20 s prior bound in all insertions) is not identified, so the region-factor prior should not be copied into the simulator as a measured value. (5) Arousal, oscillation, lick and movement-lag structure are not modelled.

**Is a more complex model justified?** Not on these data. k = 2 is the only rank that helps on average, and the gain over M4 is 0.026 bits/spike (paired SD of the difference 0.015; 6 of 6 insertions). Going from k = 2 to 5 or 10 does not help (k = 10 is lower than k = 2 on the validation mean). A switching LDS or an LFADS/RNN sequence model is worth testing only because the population-timescale requirement (item 3 above) is unmet; it is **NOT EVALUATED** here (no PyTorch, and the simpler latent has not been fixed yet).
