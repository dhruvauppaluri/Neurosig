# Generator acceptance

Command: `python -m simfactory.acceptance --priors ibl_v1`. Priors `ibl_v1`, digest `c6b68ad00b9d21ce`.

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
| 32 channels | 10.0 | 80 | 3003 | 0.45 | 1.11 | 216.3 |
| 384 channels | 10.0 | 716 | 39786 | 1.54 | 14.5 | 1090.6 |
| 384 channels | 60.0 | 716 | 236715 | 4.09 | 81.9 | 2184.7 |

Peak RSS includes the pages of the memory-mapped output trace (23 MB per second at 384 channels), which the
system can drop. The rest does not grow with duration.

## Detector and localizer against simulator truth

Detector `real_v2` (30 kHz, CAR, 4 sigma), amplitude localizer with baseline subtraction, 10 s sessions. The
null columns are the same localizer at spike-free times, scored against the same truth. The peak-channel columns put
every event at its loudest site. The first error columns are 3-D and include depth away from the shank, which
these sites barely constrain and whose spread is assumed; the last three are along the shank.

| probe | seed | neurons | precision | recall | f1 | chance f1 | median error um | null error um | no baseline um | peak channel um | axial um | null axial um | peak channel axial um |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| np1_32 | 3 | 43 | 0.964 | 0.647 | 0.774 | 0.275 | 55.4 | 140 | 55.4 | 45.2 | 11.8 | 73.3 | 7.22 |
| np1_32 | 7 | 80 | 0.818 | 0.529 | 0.642 | 0.109 | 47.9 | 157 | 48.1 | 41.3 | 12.9 | 108 | 9.26 |
| np1_32 | 11 | 50 | 0.917 | 0.545 | 0.684 | 0.15 | 36.3 | 130 | 36 | 31.7 | 14.1 | 105 | 9.14 |
| np1_32 | 12 | 31 | 0.832 | 0.667 | 0.74 | 0.0919 | 50.8 | 125 | 51.9 | 39.5 | 12 | 101 | 8.95 |
| np1_384 | 3 | 386 | 0.895 | 0.765 | 0.825 | 0.186 | 51 | 124 | 51.1 | 40.2 | 9 | 68.6 | 8.5 |
| np1_384 | 7 | 716 | 0.881 | 0.64 | 0.741 | 0.157 | 47.3 | 104 | 47.5 | 40.1 | 8.91 | 70.1 | 9.59 |
| np1_384 | 11 | 530 | 0.927 | 0.625 | 0.747 | 0.208 | 42 | 111 | 42.8 | 35.4 | 10.8 | 79.1 | 9.6 |
| np1_384 | 12 | 514 | 0.874 | 0.573 | 0.692 | 0.163 | 44.9 | 114 | 44.8 | 38.1 | 10.3 | 74.1 | 8.17 |

Along the shank the amplitude localizer beats the loudest-site baseline in 1 of 8 sessions. Being better than the null does not make it better than that baseline.

## Evidence behind the priors

* measured: amplitudes, behavior, channel_quality, density, drift, rates, waveform_shapes
* placeholder: background, history, latent_dynamics
* inferred: footprints, loadings, noise, trajectories, tuning

| parameter | evidence |
|---|---|
| accuracy_by_contrast | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| adapt_gain_mean | placeholder: not estimated (needs a history fit beyond ISI statistics) |
| adapt_tau_ms | placeholder: not estimable from the public tables; placeholder kept |
| arousal_gain_sd | placeholder: not estimated; placeholder kept |
| arousal_tau_s | placeholder: not estimated; placeholder kept |
| broad.decay_um | inferred: median and half the 16-84 % range over 639 broad units (exponential footprint fit) |
| broad.peak_to_trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| broad.prepeak_ratio | measured: median and half the 16-84 % range over 822 broad units |
| broad.propagation_ms_per_mm | inferred: median and half the 16-84 % range over 755 broad units |
| broad.repol_ms | measured: median and half the 16-84 % range over 818 broad units |
| broad.repol_ratio | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| broad.trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| burst_gain_mean | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| burst_tau_ms | placeholder: not estimable from the public tables; placeholder kept |
| choice_gain_sd | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| contrasts | measured: contrast levels of the BWM trials |
| dead_fraction_mean | measured: channels.labels == 1 over 12 fetched sessions |
| global_loading_sd | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| global_tau_s | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| hash_amplitude_uv | placeholder: not estimable from the public tables; placeholder kept |
| hash_rate_hz | placeholder: not estimable from the public tables; placeholder kept |
| hash_units_per_mm | placeholder: not estimable from the public tables; placeholder kept |
| lick_gain_sd | placeholder: not estimated; placeholder kept |
| lick_rate_hz | measured: 1 / median within-bout interval after merging detections closer than 50 ms, median of 8 calibration sessions |
| ln_amplitude_mean | measured: table mean of ln amplitude shifted by -0.336, the median ln ratio of the mean-waveform trough on the peak site to the table amplitude over 1122 fetched units |
| ln_amplitude_sd | measured: sd of ln_amp_uv over good units (label 1), calibration split, table level |
| ln_common_noise_uv_mean | measured: sqrt(raw^2 - CAR^2) of MAD noise in one raw 1 s chunk of 12 insertions |
| ln_common_noise_uv_sd | measured: sqrt(raw^2 - CAR^2) of MAD noise in one raw 1 s chunk of 12 insertions |
| ln_density_scale_sd | measured: SD over insertions of ln(median units per mm) |
| ln_drift_um_mean | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| ln_drift_um_sd | measured: SD of the same across fetched sessions |
| ln_noise_uv_mean | inferred: raw AP chunks: generator noise such that total CAR noise (noise, hash and spikes) matches; the hash share itself is a placeholder |
| ln_noise_uv_sd | inferred: raw AP chunks: generator noise such that total CAR noise (noise, hash and spikes) matches; the hash share itself is a placeholder |
| log10_rate_mean | measured: mean of log10_rate_hz over good units (label 1), calibration split, table level |
| log10_rate_sd | measured: sd of log10_rate_hz over good units (label 1), calibration split, table level |
| movement_dir_gain_sd | placeholder: not estimated; placeholder kept |
| movement_duration_s | inferred: matched so that wheel_bouts returns the calibration medians |
| movement_gain_mean | inferred: GLM-lite gain (sqrt counts, 100 ms bins, OLS on shared design) |
| movement_gain_sd | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| movement_lag_s_mean | placeholder: not estimated; placeholder kept |
| movement_lag_s_sd | placeholder: not estimated; placeholder kept |
| narrow.decay_um | inferred: median and half the 16-84 % range over 188 narrow units (exponential footprint fit) |
| narrow.peak_to_trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow.prepeak_ratio | measured: median and half the 16-84 % range over 300 narrow units |
| narrow.propagation_ms_per_mm | inferred: median and half the 16-84 % range over 223 narrow units |
| narrow.repol_ms | measured: median and half the 16-84 % range over 300 narrow units |
| narrow.repol_ratio | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow.trough_ms | inferred: matched so that the feature estimator returns the calibration median on generated templates; spread is the measured one |
| narrow_fraction | measured: fraction of fetched calibration units with peak-to-trough < 0.35 ms |
| noise_band_db | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noise_shared_fraction | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noise_spatial_um | inferred: raw AP chunks: spectrum and channel correlation at 30 and 120 um after CAR match |
| noisy_fraction_mean | measured: channels.labels == 2 over 12 fetched sessions |
| osc_bandwidth_hz | placeholder: not estimated; placeholder kept |
| osc_hz | placeholder: not estimated; placeholder kept |
| osc_loading_sd | placeholder: not estimated; placeholder kept |
| private_loading_sd | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| reaction_time_ln_sd | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| reaction_time_median_s | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| refractory_ms | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| region_loading_mean_ratio | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| region_loading_sd | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| region_tau_s | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| reward_gain_sd | placeholder: not estimated; placeholder kept |
| spontaneous_move_rate_hz | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| stim_gain_sd | inferred: matched by simulation to the calibration windows (refine.py), using the same estimator on both sides |
| trajectories | inferred: tip and axis from a line fit of CCF position against axial depth |
| trial_interval_s | measured: from trials.pqt (bwm_include) or fetched wheel/licks, calibration sessions |
| units_per_mm | measured: mean units (label >= 0.66) per mm over insertion-region cells with span >= 60 um; n = cells |
| wheel_speed_peak_rad_s | inferred: matched so that wheel_bouts returns the calibration medians |
