# Generator acceptance

Command: `python -m simfactory.acceptance --priors ibl_v3`. Priors `ibl_v3`, digest `840e08c472e116e8`.

| check | result |
|---|---|
| two seeds differ in neurons | True |
| two seeds differ in latents | True |
| two seeds differ in spikes | True |
| two seeds differ in trace | True |
| same seed gives identical truth and trace checksums | True |
| a new noise seed changes the trace | True |
| a new noise seed alters nothing but noise | True (truth arrays changed: none) |

## Runtime and memory

One process per session, on a shared 4-core container.

| probe | simulated s | neurons | spikes | truth s | render and save s | peak RSS MB |
|---|---|---|---|---|---|---|
| 32 channels | 10.0 | 19 | 3791 | 0.42 | 0.81 | 218.0 |
| 384 channels | 10.0 | 290 | 65978 | 1.61 | 13.7 | 1079.4 |
| 384 channels | 60.0 | 290 | 393921 | 5.89 | 77.6 | 2261.2 |

Peak RSS includes the pages of the memory-mapped output trace (23 MB per second at 384 channels), which the
system can drop. The rest does not grow with duration.

## Detector and localizer against simulator truth

Detector `real_v2` (30 kHz, CAR, 4 sigma), amplitude localizer with baseline subtraction, 10 s sessions. The
null columns are the same localizer at spike-free times, scored against the same truth. The peak-channel columns put
every event at its loudest site. The first error columns are 3-D and include depth away from the shank, which
these sites barely constrain and whose spread is assumed; the last three are along the shank.

| probe | seed | neurons | precision | recall | f1 | chance f1 | median error um | null error um | no baseline um | peak channel um | axial um | null axial um | peak channel axial um |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| np1_32 | 3 | 17 | 0.898 | 0.87 | 0.884 | 0.132 | 45.2 | 143 | 47.6 | 40.1 | 10.6 | 105 | 5.24 |
| np1_32 | 7 | 19 | 0.94 | 0.833 | 0.884 | 0.166 | 68 | 132 | 67.8 | 64.8 | 14.7 | 91.2 | 14 |
| np1_32 | 11 | 43 | 0.919 | 0.722 | 0.809 | 0.139 | 46.4 | 120 | 46.5 | 43.5 | 14.6 | 97.3 | 8.57 |
| np1_32 | 12 | 23 | 0.292 | 0.629 | 0.399 | 0.0207 | 47.5 | 115 | 47.7 | 44.2 | 10.8 | 95.1 | 10.5 |
| np1_384 | 3 | 358 | 0.916 | 0.806 | 0.857 | 0.195 | 47.6 | 128 | 47.5 | 40.9 | 10.1 | 72.4 | 9.99 |
| np1_384 | 7 | 290 | 0.96 | 0.7 | 0.809 | 0.27 | 44.7 | 110 | 44.2 | 38.3 | 12.4 | 76.2 | 11.5 |
| np1_384 | 11 | 504 | 0.917 | 0.737 | 0.817 | 0.188 | 44.9 | 104 | 45.5 | 40.5 | 10.5 | 80.1 | 10.1 |
| np1_384 | 12 | 393 | 0.792 | 0.692 | 0.739 | 0.137 | 44.3 | 106 | 43.8 | 38.5 | 9.63 | 83.4 | 10.1 |

Along the shank the amplitude localizer beats the loudest-site baseline in 1 of 8 sessions. Being better than the null does not make it better than that baseline.

## Evidence behind the priors

* measured: amplitudes, behavior, channel_quality, density, drift, rates, waveform_shapes
* placeholder: background, latent_dynamics
* inferred: footprints, history, loadings, noise, trajectories, tuning

| parameter | evidence |
|---|---|
| accuracy_by_contrast | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| adapt_gain_mean | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| adapt_gamma_shape | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| adapt_suppression_max | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| adapt_tau_ln_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| adapt_tau_ms | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| arousal_gain_sd | placeholder: not estimated; placeholder kept |
| arousal_tau_s | placeholder: not estimated; placeholder kept |
| broad.decay_um | inferred: median and half the 16-84 % range over 639 broad units (exponential footprint fit) |
| broad.peak_to_trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| broad.prepeak_ratio | measured: median and half the 16-84 % range over 822 broad units |
| broad.propagation_ms_per_mm | inferred: median and half the 16-84 % range over 755 broad units |
| broad.repol_ms | measured: median and half the 16-84 % range over 818 broad units |
| broad.repol_ratio | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| broad.trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| burst_gain_mean | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| burst_gamma_shape | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| burst_tau_ms | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| choice_gain_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| contrasts | measured: contrast levels of the BWM trials |
| dead_fraction_mean | measured: channels.labels == 1 over 12 fetched sessions |
| decay_um | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| footprint_field | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| global_loading_sd | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| global_tau_s | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| hash_amplitude_uv | placeholder: not estimable from the public tables; placeholder kept |
| hash_rate_hz | placeholder: not estimable from the public tables; placeholder kept |
| hash_units_per_mm | placeholder: not estimable from the public tables; placeholder kept |
| lick_gain_sd | placeholder: not estimated; placeholder kept |
| lick_rate_hz | measured: 1 / median within-bout interval after merging detections closer than 50 ms, median of 8 calibration sessions |
| ln_amplitude_mean | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| ln_amplitude_sd | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| ln_common_noise_uv_mean | measured: sqrt(raw^2 - CAR^2) of MAD noise in one raw 1 s chunk of 12 insertions |
| ln_common_noise_uv_sd | measured: sqrt(raw^2 - CAR^2) of MAD noise in one raw 1 s chunk of 12 insertions |
| ln_density_scale_sd | measured: 0: the density of every recording is part of its trajectory |
| ln_drift_um_mean | inferred: drift RMS of 74 calibration mice, same estimator on both sides |
| ln_drift_um_sd | measured: SD of the same across fetched sessions |
| ln_noise_uv_mean | inferred: raw AP chunks: generator noise such that total CAR noise (noise, hash and spikes) matches; the hash share itself is a placeholder |
| ln_noise_uv_sd | inferred: raw AP chunks: generator noise such that total CAR noise (noise, hash and spikes) matches; the hash share itself is a placeholder |
| local.length_um | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.loading_cv | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.loading_mean | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.loading_rate_slope | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.state_loading_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.state_tau_s | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.tau_s | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| local.wide_fraction | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| log10_rate_lower_ratio | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| log10_rate_mean | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| log10_rate_sd | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| log10_rate_session_sd | measured: SD over calibration mice of the mean log10 rate after removing region means, less unit sampling error |
| movement_dir_gain_sd | placeholder: not estimated; placeholder kept |
| movement_duration_s | inferred: matched so that wheel_bouts returns the calibration medians |
| movement_gain_mean | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| movement_gain_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| movement_lag_s_mean | placeholder: not estimated; placeholder kept |
| movement_lag_s_sd | placeholder: not estimated; placeholder kept |
| narrow.decay_um | inferred: median and half the 16-84 % range over 188 narrow units (exponential footprint fit) |
| narrow.peak_to_trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow.prepeak_ratio | measured: median and half the 16-84 % range over 300 narrow units |
| narrow.propagation_ms_per_mm | inferred: median and half the 16-84 % range over 223 narrow units |
| narrow.repol_ms | measured: median and half the 16-84 % range over 300 narrow units |
| narrow.repol_ratio | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow.trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow_fraction | measured: share of units with trough-to-peak below 0.35 ms per region, shrunk towards the division, 74 calibration mice |
| noise_band_db | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noise_shared_fraction | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noise_spatial_um | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noisy_fraction_mean | measured: channels.labels == 2 over 12 fetched sessions |
| osc_bandwidth_hz | placeholder: not estimated; placeholder kept |
| osc_hz | placeholder: not estimated; placeholder kept |
| osc_loading_sd | placeholder: not estimated; placeholder kept |
| peak_to_trough_ms | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| private.fast_fraction | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| private.fast_tau_s | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| private.ln_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| private.rate_slope | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| private.scale | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| private.slow_tau_s | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| private_loading_sd | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| rate_floor_hz | assumed: low enough not to shape the distribution; a tenth of the real units fire below 0.04 Hz in the 300 s window |
| reaction_time_ln_sd | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| reaction_time_median_s | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| refractory_ln_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| refractory_ms | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| region_loading_mean_ratio | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| region_loading_sd | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| region_tau_s | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| reward_gain_sd | placeholder: not estimated; placeholder kept |
| shared.loading_mean_ratio | inferred: value of ibl_v2; unused in latent mode task_local |
| shared.loading_sd | inferred: value of ibl_v2; unused in latent mode task_local |
| shared.region_fraction | inferred: value of ibl_v2; unused in latent mode task_local |
| shared.tau_s | inferred: value of ibl_v2; unused in latent mode task_local |
| spontaneous_move_rate_hz | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| stim_gain_sd | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| trajectories | measured: paths of 74 calibration insertions and the units found per stretch; tip and axis from a line fit of CCF position against axial depth |
| trial_interval_s | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| tuning.movement_rate_slope | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| tuning.peak_rate_hz | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| tuning.rate_slope | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| tuning.tail | inferred: fitted by simulation to 74 calibration windows (refine_v3.py), same estimators on both sides; parameters trade off, so the statistics are constrained and not each value |
| unit_library | measured: template parameters that reproduce the features of real calibration units |
| units_per_mm | measured: mean units (label >= 0.66) per mm over insertion-region cells with span >= 60 um; n = cells |
| wheel_speed_peak_rad_s | inferred: matched so that wheel_bouts returns the calibration medians |
