# NEUROSIG-BF-2 builder report

Builder: R2D2 through Grok Build.  
Worktree: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2`  
Base: `6ce4e38daf66e759d1db52332c09bd5e3168f35c`  
Branch: `r2d2/neurosig-brain-factory-2`  
This report records follow-up prompt 1 calibration and correction 1. It is not a review, and the work is not marked verified.

Priors were fit from the calibration split only. Locked test insertions were listed and not downloaded, loaded, or scored. Unfitted quantities remain labeled placeholders.

## Repository audit

Inspected before writing calibration code:

- `.neurosig-bf-2/spec.md`, `.neurosig-bf-2/brain-factory-brief.md` follow-up 1, `.neurosig-bf-2/grok-prompt.md`
- `edge/simfactory/` slice 1, including placeholder priors and `fit_priors_from_unit_table`
- Existing IBL path: `edge/ibl.py`, `edge/phase13/ibl_data.py`, `scripts/phase13/fetch_ibl13.py`, `scripts/setup_ibl.sh`, `edge/requirements-ibl.txt`
- `reports/phase13/ibl_inventory.json` (insertions A–S)

What already existed on disk at the start of this follow-up:

- No `data/ibl-venv` and no local ONE cache of the Brain Wide Map.
- `data/neuropixels/ibl_s3/` held only a small inspect sample and `openalyx_cache.zip`.
- `data/neuropixels/steinmetz/dandi/inspect.nwb` was a single inspect file, not the calibration set.
- Existing IBL loaders require ONE/ibllib. Those packages were not installed. Calibration used public S3 ALF files, `numpy`, `h5py`, and `pyarrow` instead of installing the IBL stack.

Inventory built for this run:

- IBL: 91 brain-wide-map insertions after one-insertion-per-subject filtering, sorting revision `#2024-05-06#`, `spikes.times` size 8–180 MB.
- Steinmetz 2019 DANDI 000017: 39 NWB sessions, 14.68 GB total on DANDI.

Download destination: `data/neuropixels/bf2_calibration/` (gitignored).  
Loaded sizes after the run: IBL 4.1 GB, Steinmetz 5.7 GB.

## Split

Split by mouse/subject, seed `20261226`. Manifest: `.neurosig-bf-2/calibration/split_manifest.json`.

IBL, 24 capped subjects:

- Calibration: DY_014, DY_018, KS023, KS094, NR_0021, NYU-11, PL033, SWC_052, SWC_058, UCLA034, UCLA035, ZFM-01935, ZM_2241, ibl_witten_13
- Validation: DY_009, NR_0027, NYU-47, ibl_witten_19, ibl_witten_26
- Locked test, not downloaded: CSH_ZAD_011, KS022, KS052, NYU-40, PL015

Steinmetz:

- Calibration: Hench, Lederberg, Muller, Richards, Tatum, Theiler
- Validation: Cori, Forssmann
- Locked test, not downloaded: Moniz, Radnitz

The manifest lists every Steinmetz session for those mice. Fitting and validation used at most two downloaded sessions per calibration/validation mouse. Loaded sessions: 25 calibration, 9 validation. Locked test loaded: false.

Both manifest copies, `.neurosig-bf-2/calibration/split_manifest.json` and `edge/simfactory/fixtures/calibration_split_manifest.json`, record session IDs, subject IDs, quality filters, split assignment, regions, and exclusion reasons. Loaded calibration and validation rows copy `regions` and `exclusion` from the session summaries. Steinmetz calibration or validation sessions that were listed but not loaded keep `regions: null` and `exclusion: {not_loaded: true}`. Locked-test rows were not loaded. Those rows record `regions: null`, `exclusion: null`, and the note `Locked-test regions and exclusions were not loaded.`

Quality filters:

- IBL: `clusters.metrics` `label >= 1` and at least 20 spikes
- Steinmetz: `phy_annotations >= 2` and at least 20 spikes

UCLA035 kept 0 units: all 305 clusters had `label < 1`. That insertion contributed recording summaries only. Its manifest row records `regions: []` and `exclusion.kept: 0`.

## Directly measured quantities

These numbers come from files actually loaded. They are not factory placeholders.

Calibration-split unit table, 11,097 kept units (809 IBL, 10,288 Steinmetz):

| Quantity | n | median | mean | p10 | p90 |
|---|---:|---:|---:|---:|---:|
| Firing rate (Hz) | 11097 | 1.816 | 3.760 | 0.206 | 8.887 |
| Amplitude (µV) | 11097 | 109.10 | 130.91 | 54.91 | 230.81 |
| ISI CV | 11097 | 2.039 | 3.396 | 1.189 | 6.709 |
| Waveform peak-to-trough (s) | 11097 | 0.000533 | 0.000537 | 0.000267 | 0.000767 |
| Waveform asymmetry | 11097 | 0.927 | 0.700 | -0.002 | 1.000 |

Pairwise spike-count correlation, 50 ms bins, calibration sessions with at least two kept units: median 0.0083, mean 0.0135, n = 24 session summaries.

IBL calibration insertions, destriped AP RMS (`_iblqc_ephysChannels.apRMS` row 1, volts to µV):

- Session medians: 13.98, 15.17, 12.94, 11.43, 9.08, 12.71, 14.04, 13.98, 14.86, 10.58, 8.51, 11.40, 11.72, 11.99 µV
- Dead-channel fraction (`RMS < 1 µV`): 0.0 on every loaded IBL calibration insertion
- Noisy-channel fraction (`RMS > 3 × session median`): 0.0 to 0.0052

IBL drift from `drift.um`: calibration `drift_um_per_s` ranged from 0.00083 to 0.140.

Behavior, calibration sessions:

- Trial duration medians were about 3.4–5.3 s
- IBL lick rates were about 1.2–28.6 Hz
- Steinmetz lick rates were about 0.19–1.41 Hz
- Stimulus-locked rate deltas were measured per session; UCLA035 had no kept units, so its delta is null

Steinmetz NWB files also contained pupil area. IBL pupil and pose tracks were not loaded.

Spatial footprint summaries (`n_channels_above_half`, `decay_um`) were computed per unit from templates and probe coordinates. They were not written into factory waveform priors.

## Inferred quantities

Fitted table: `bf2-ibl-steinmetz-v1` in `.neurosig-bf-2/calibration/fitted_priors.json` and `edge/simfactory/fixtures/fitted_priors_bf2.json`.

Hierarchical shrinkage used kappa = 8 toward the calibration-split global mean. Effective sample size is the region unit count.

Global fallback after the fit:

- baseline rate 3.760 Hz, std 6.298 Hz
- amplitude 109.10 µV, std 83.71 µV
- refractory 4.733 ms
- burst gain 1.041

Largest calibration regions by unit count, raw mean rate then shrunk mean:

| Region | n | raw Hz | shrunk Hz |
|---|---:|---:|---:|
| root | 1398 | 2.302 | 2.311 |
| PL | 817 | 3.307 | 3.312 |
| MOs | 678 | 1.607 | 1.632 |
| LP | 618 | 3.503 | 3.507 |
| VISam | 595 | 2.572 | 2.588 |
| PO | 551 | 4.339 | 4.331 |
| CA1 | 421 | 2.114 | 2.145 |
| VISp | 262 | 1.380 | 1.451 |

112 region keys were written, including `GLOBAL_FALLBACK`. Sparse regions with n = 1 moved strongly toward the global mean, which is the intended shrinkage behavior.

Recording priors inferred from IBL calibration sessions only, because Steinmetz NWB files have no raw AP traces:

- `noise_uv` = 12.353 (median of session destriped RMS)
- `dead_channel_fraction` = 0.0
- `noisy_channel_fraction` = 0.0
- `drift_um_per_s` = 0.0449
- `drift_wobble_um` = 5.718 (median drift span / 10)

Behavior priors inferred from calibration-session medians:

- `trial_duration_s` = 3.900
- `stimulus_onset_s` = 0.775
- `choice_delay_s` = 0.284
- `lick_rate_hz` = 5.078

Waveform class `width_scale` was inferred by dividing measured peak-to-trough by a 0.45 ms reference:

- narrow 0.593
- broad 1.259
- triphasic 1.185

Waveform `asymmetry` was inferred as `clip(1 + median asymmetry, 0.5, 1.8)` and landed on 1.8 for all three classes.

Burst gain was inferred as `1 + shrunk burst fraction`. Refractory was inferred as the shrunk mean of the 1st percentile of each unit's ISI.

## Assumptions

- IBL public S3 ALF files with UUID suffixes are equivalent to the default Alyx datasets for the selected revision.
- IBL `clusters.amps` and AP RMS are in volts. Converted to µV by `× 1e6`.
- IBL AP RMS row 1 is the destriped noise estimate.
- Steinmetz `spike_amps` have no unit in DANDI 000017. Magnitudes near 100–200 were treated as µV.
- Steinmetz `waveform_mean` has no declared unit. Width and asymmetry used the template shape only. `waveform_duration` is the template window, not peak-to-trough.
- Steinmetz `peak_channel` is 1-based; `units/electrodes` are 0-based.
- Steinmetz `phy_annotations >= 2` keeps both Good (2) and Unsorted (3). In one calibration session, Hench 2017-06-15, that kept 3 Good units and 1,154 Unsorted units.
- One IBL insertion per mouse, and at most two Steinmetz sessions per downloaded mouse, is enough for this calibration pass.
- Coarse regions strip laminar suffixes only when the parent acronym is at least 3 characters, so `VISp5` becomes `VISp` and `CA1` stays `CA1`.
- Factory comparison uses a stylized Neuropixels-like probe, not the recorded CCF trajectory.
- Combined IBL+Steinmetz unit tables can share one factory prior, even though the two datasets differ in curation, amplitude units, and behavior rates.

## Quantities still using placeholders

These remain placeholders because they were not measured from the loaded files, or because the factory mapping was not fit:

- Channel covariance / `recording.neighbor_corr` (raw AP `.cbin` was not decoded)
- `recording.gain_std`, `recording.offset_uv_std`
- `recording.common_mode_uv`
- `recording.artifact_rate_hz`, `recording.artifact_amplitude_uv`
- `behavior.wheel_gain` (wheel speed was summarized, factory gain was not fit)
- Region `excitatory_fraction` (kept at 0.8)
- Waveform `repolarization` and `jitter_samples`
- SNR (IBL metrics used here have no SNR field; Steinmetz NWB units used here have no SNR field)
- IBL pupil and pose
- Steinmetz limb pose
- Factory latent-factor mapping onto firing rates (unchanged from slice 1)
- Spatial footprint decay as a factory prior

`list_placeholder_priors` reported 126 remaining placeholder rows on the fitted table, mostly per-region excitatory fractions plus the recording/behavior/waveform fields above.

Do not describe those placeholder values as calibrated. The recording and behavior objects are marked `fitted` at the object level because some fields were fit; `quantity_status` is the field-level authority.

## Failure modes: synthetic vs real

Validation comparison used 9 held-out sessions. Locked test was not touched. Synthetic sessions were 4.0 s, at most 48 neurons, 384-channel stylized geometry, with coarse region weights from the validation insertion.

Correction 1 keeps every validation region in those synthetic weights, including names absent from the fitted table. `population._choose_region` maps an absent name to `GLOBAL_FALLBACK`. The comparison reports `fallback_share`: the fraction of validation units whose coarse region is represented by that global fallback.

Median Wasserstein distance after correction 1:

- firing rate: 1.618 Hz
- CV: 2.336

Per validation session:

| Session | real median Hz | synthetic median Hz | rate W | real median CV | synthetic median CV | fallback share |
|---|---:|---:|---:|---:|---:|---:|
| IBL DY_009 | 5.990 | 5.000 | 4.830 | 2.695 | 0.828 | 0.627 (69/110) |
| IBL NR_0027 | 1.411 | 2.625 | 1.618 | 4.052 | 0.754 | 0.700 (7/10) |
| IBL NYU-47 | 4.664 | 3.000 | 7.551 | 3.666 | 0.721 | 0.000 (0/12) |
| IBL ibl_witten_19 | 3.048 | 4.375 | 0.916 | 2.077 | 0.876 | 0.716 (48/67) |
| IBL ibl_witten_26 | 20.286 | 5.750 | 27.704 | 2.544 | 0.847 | 0.347 (42/121) |
| Steinmetz Forssmann 2017-11-01 | 1.415 | 3.625 | 2.020 | 1.873 | 0.822 | 0.000 (0/1769) |
| Steinmetz Cori 2016-12-14 | 1.903 | 1.500 | 1.345 | 1.885 | 0.833 | 0.000 (0/734) |
| Steinmetz Forssmann 2017-11-02 | 0.955 | 1.750 | 1.471 | 1.612 | 0.872 | 0.000 (0/1077) |
| Steinmetz Cori 2016-12-17 | 1.739 | 3.500 | 1.164 | 1.654 | 0.811 | 0.282 (302/1070) |

Observed mismatches:

- Synthetic CV stayed near 0.72–0.88. Real validation CV medians were 1.61–4.05. The slice-1 point process does not reproduce real ISI irregularity.
- ibl_witten_26 validation median rate was 20.3 Hz. The synthetic median was 5.8 Hz. A global/region baseline prior did not capture that insertion.
- Some validation regions were absent from the calibration region table, including ND, APN, AHN, VISpm, PARN. Those names stay in the synthetic composition and are drawn from `GLOBAL_FALLBACK`. The fallback share is the remaining name-match gap.
- Synthetic sessions used 4 s and at most 48 neurons. Real sessions lasted much longer and, for Steinmetz, contained hundreds to thousands of kept units.
- Pairwise correlation was measured on real data (calibration median 0.008) and was not used as a fitted factory coupling prior. Slice 1 still has no sparse neuron-to-neuron coupling.
- IBL `root` accounted for 1,398 calibration units. That label is outside brain tissue, not a physiological area prior.
- Combined lick-rate fitting mixed IBL rates near 5–9 Hz with Steinmetz rates below 1.5 Hz.

## Files changed

Modified:

- `docs/brain-factory.md`
- `edge/simfactory/__init__.py`
- `edge/simfactory/generate.py`
- `edge/simfactory/population.py`
- `edge/simfactory/priors.py`
- `edge/simfactory/session.py`
- `edge/tests/test_simfactory.py`

Added:

- `edge/simfactory/calibration/` (`__init__.py`, `__main__.py`, `io_util.py`, `regions.py`, `split.py`, `extract.py`, `shrink.py`, `inventory.py`, `load_ibl.py`, `load_steinmetz.py`, `fit.py`, `compare.py`, `pipeline.py`)
- `edge/simfactory/requirements-calibration.txt`
- `edge/simfactory/fixtures/fitted_priors_bf2.json`
- `edge/simfactory/fixtures/calibration_split_manifest.json`
- `edge/tests/test_simfactory_calibration.py`
- `.neurosig-bf-2/builder-report.md`
- `.neurosig-bf-2/calibration/split_manifest.json`
- `.neurosig-bf-2/calibration/fitted_priors.json`
- `.neurosig-bf-2/calibration/calibration_run.json`

Correction 1 also changed:

- `edge/simfactory/calibration/compare.py`
- `edge/simfactory/calibration/pipeline.py`
- `edge/simfactory/calibration/split.py`
- `edge/tests/test_simfactory_calibration.py`
- `.neurosig-bf-2/builder-report.md`
- `.neurosig-bf-2/calibration/split_manifest.json`
- `edge/simfactory/fixtures/calibration_split_manifest.json`
- `.neurosig-bf-2/calibration/calibration_run.json`

The fitted prior files were unchanged.

Not committed: `data/`, virtualenvs, caches, `__pycache__`, downloaded ALF/NWB files.

Existing reports under `reports/` and `.neurosig-bf-1/builder-report.md` were left unchanged.

## Commands, exit codes, tests

```text
.venv/bin/python -m unittest edge.tests.test_simfactory edge.tests.test_simfactory_calibration
# exit 0, 25 tests, OK

PYTHONUNBUFFERED=1 .venv/bin/python -m edge.simfactory.calibration --out .neurosig-bf-2/calibration
# exit 0
# calibration complete: 25 calibration sessions, 9 validation sessions, locked test loaded=False
```

An earlier download attempt failed because ALF matching split `spikes.times.npy` on the first dot. That matcher was fixed, then the successful commands above were run. A `--no-download` refit after the waveform-duration and `CA1` region fixes also exited 0; the committed JSON is from the final full pipeline run.

Correction 1:

```text
PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m edge.simfactory.calibration --no-download --out .neurosig-bf-2/calibration
# exit 0
# calibration complete: 25 calibration sessions, 9 validation sessions, locked test loaded=False

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest edge.tests.test_simfactory edge.tests.test_simfactory_calibration
# exit 0, 28 tests, OK
```

The correction rerun used the already downloaded cache under `data/neuropixels/bf2_calibration/`. Locked test loaded: false. No new dataset was downloaded.

No large dependency install was done in this continuation. `pyarrow` 21.0.0 was already present in `.venv`.

## Out of scope, not started

Latent dynamics, kinematics, stress tests, dashboard, RTL, FPGA, formal verification, localization rewrite, decoding rewrite, merge, push to main, PR #8.
