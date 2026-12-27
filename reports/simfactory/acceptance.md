# Generator acceptance

Command: `python -m simfactory.acceptance --priors ibl_v2`. Priors `ibl_v2`, digest `b29afa664fea9ec8`.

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
| 32 channels | 10.0 | 80 | 2866 | 0.54 | 0.98 | 224.7 |
| 384 channels | 10.0 | 716 | 39579 | 2.08 | 15.27 | 1077.1 |
| 384 channels | 60.0 | 716 | 238169 | 7.53 | 83.36 | 2200.4 |

Peak RSS includes the pages of the memory-mapped output trace (23 MB per second at 384 channels), which the
system can drop. The rest does not grow with duration.

## Detector and localizer against simulator truth

Detector `real_v2` (30 kHz, CAR, 4 sigma), amplitude localizer with baseline subtraction, 10 s sessions. The
null columns are the same localizer at spike-free times, scored against the same truth. The peak-channel columns put
every event at its loudest site. The first error columns are 3-D and include depth away from the shank, which
these sites barely constrain and whose spread is assumed; the last three are along the shank.

| probe | seed | neurons | precision | recall | f1 | chance f1 | median error um | null error um | no baseline um | peak channel um | axial um | null axial um | peak channel axial um |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| np1_32 | 3 | 43 | 0.976 | 0.604 | 0.746 | 0.298 | 57.2 | 160 | 56.6 | 48.8 | 15.6 | 124 | 13.2 |
| np1_32 | 7 | 80 | 0.767 | 0.439 | 0.559 | 0.0936 | 48 | 137 | 48.1 | 43.2 | 13.3 | 98.5 | 10.1 |
| np1_32 | 11 | 50 | 0.899 | 0.535 | 0.671 | 0.145 | 38.4 | 140 | 38.8 | 32.3 | 12.9 | 124 | 13.8 |
| np1_32 | 12 | 31 | 0.819 | 0.597 | 0.691 | 0.0892 | 54 | 138 | 55.4 | 46.4 | 11 | 109 | 12 |
| np1_384 | 3 | 386 | 0.883 | 0.733 | 0.801 | 0.196 | 48.8 | 134 | 48.7 | 41.1 | 10.9 | 78.2 | 11.5 |
| np1_384 | 7 | 716 | 0.874 | 0.593 | 0.707 | 0.152 | 46.9 | 106 | 47.8 | 44.4 | 13.3 | 59 | 14.5 |
| np1_384 | 11 | 530 | 0.93 | 0.579 | 0.714 | 0.217 | 44.9 | 104 | 45.8 | 38.4 | 11.9 | 76 | 12.4 |
| np1_384 | 12 | 514 | 0.877 | 0.522 | 0.654 | 0.173 | 48.2 | 106 | 48.3 | 42.2 | 16.8 | 78.8 | 14.1 |

Along the shank the amplitude localizer beats the loudest-site baseline in 5 of 8 sessions. Being better than the null does not make it better than that baseline.

## Evidence behind the priors

* measured: amplitudes, behavior, channel_quality, density, drift, rates, waveform_shapes
* placeholder: background, latent_dynamics
* inferred: footprints, history, loadings, noise, trajectories, tuning

| parameter | evidence |
|---|---|
| accuracy_by_contrast | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| adapt_gain_mean | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| adapt_gamma_shape | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| adapt_tau_ln_sd | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| adapt_tau_ms | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| arousal_gain_sd | placeholder: not estimated; placeholder kept |
| arousal_tau_s | placeholder: not estimated; placeholder kept |
| broad.decay_um | inferred: median and half the 16-84 % range over 639 broad units (exponential footprint fit) |
| broad.peak_to_trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| broad.prepeak_ratio | measured: median and half the 16-84 % range over 822 broad units |
| broad.propagation_ms_per_mm | inferred: median and half the 16-84 % range over 755 broad units |
| broad.repol_ms | measured: median and half the 16-84 % range over 818 broad units |
| broad.repol_ratio | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| broad.trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| burst_gain_mean | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| burst_gamma_shape | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| burst_tau_ms | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| choice_gain_sd | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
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
| ln_density_scale_sd | measured: SD over insertions of ln(median units per mm) |
| ln_drift_um_mean | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| ln_drift_um_sd | measured: SD of the same across fetched sessions |
| ln_noise_uv_mean | inferred: raw AP chunks: generator noise such that total CAR noise (noise, hash and spikes) matches; the hash share itself is a placeholder |
| ln_noise_uv_sd | inferred: raw AP chunks: generator noise such that total CAR noise (noise, hash and spikes) matches; the hash share itself is a placeholder |
| log10_rate_lower_ratio | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| log10_rate_mean | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| log10_rate_sd | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| movement_dir_gain_sd | placeholder: not estimated; placeholder kept |
| movement_duration_s | inferred: matched so that wheel_bouts returns the calibration medians |
| movement_gain_mean | inferred: GLM-lite gain (sqrt counts, 100 ms bins, OLS on shared design) |
| movement_gain_sd | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| movement_lag_s_mean | placeholder: not estimated; placeholder kept |
| movement_lag_s_sd | placeholder: not estimated; placeholder kept |
| narrow.decay_um | inferred: median and half the 16-84 % range over 188 narrow units (exponential footprint fit) |
| narrow.peak_to_trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow.prepeak_ratio | measured: median and half the 16-84 % range over 300 narrow units |
| narrow.propagation_ms_per_mm | inferred: median and half the 16-84 % range over 223 narrow units |
| narrow.repol_ms | measured: median and half the 16-84 % range over 300 narrow units |
| narrow.repol_ratio | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow.trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow_fraction | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| noise_band_db | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noise_shared_fraction | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noise_spatial_um | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noisy_fraction_mean | measured: channels.labels == 2 over 12 fetched sessions |
| osc_bandwidth_hz | placeholder: not estimated; placeholder kept |
| osc_hz | placeholder: not estimated; placeholder kept |
| osc_loading_sd | placeholder: not estimated; placeholder kept |
| peak_to_trough_ms | inferred: matched on sampled neurons to calibration templates with the same estimator (match_footprint.py) |
| private.fast_fraction | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| private.fast_tau_s | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| private.ln_sd | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| private.scale | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| private.slow_tau_s | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| private_loading_sd | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| reaction_time_ln_sd | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| reaction_time_median_s | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| refractory_ln_sd | inferred: searched so that simulated units give the quantiles of ISI and Fano statistics of calibration units in three rate ranges (history_fit.py); parameters trade off, so only the statistics are constrained, not each value |
| refractory_ms | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| region_loading_mean_ratio | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| region_loading_sd | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| region_tau_s | inferred: value of ibl_v1; unused in latent mode task_shared2 (kept so that the older modes can still be run) |
| reward_gain_sd | placeholder: not estimated; placeholder kept |
| shared.loading_mean_ratio | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| shared.loading_sd | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| shared.region_fraction | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides. The direct estimate from fitted loadings is [0.085, 0.074]; a larger value here stands in for correlation inside regions that two factors do not explain |
| shared.tau_s | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| spontaneous_move_rate_hz | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| stim_gain_sd | inferred: matched by simulation to the calibration windows (refine_v2.py), using the same estimator on both sides |
| trajectories | inferred: tip and axis from a line fit of CCF position against axial depth |
| trial_interval_s | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| units_per_mm | measured: mean units (label >= 0.66) per mm over insertion-region cells with span >= 60 um; n = cells |
| wheel_speed_peak_rad_s | inferred: matched so that wheel_bouts returns the calibration medians |
