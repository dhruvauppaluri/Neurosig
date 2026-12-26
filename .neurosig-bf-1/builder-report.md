# NEUROSIG-BF-1 builder report

Builder: R2D2 through Grok Build.  
Worktree: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-1`  
Base: `55e564adb7ae03531322602eaadeaa1f335b5b44` (detached HEAD).  
This report records the first working slice. It is not a review, and the slice is not marked complete.

Priors in this slice are **placeholders**. They were not calibrated on IBL, Steinmetz, or any other real recording.

## Repository audit

Inspected before writing code:

- `README.md`, `SHOWCASE.md`, `AGENTS.md`
- `edge/forward.py`, `edge/types.py`, `edge/geometry.py`, `edge/ibl.py`, `edge/ibl_eval.py`
- `edge/localize/`, `edge/decode/`
- `scripts/smoke_mearec.py`, `scripts/real_detector.py`, `scripts/fixed_point_model.py`
- Existing tests under `tests/` and `edge/tests/`
- Narrower simulators: `edge/phase8/synth.py`, `edge/phase12/biosim.py`, `edge/phase14/drift_sim.py`, `edge/phase14/neuron_model.py`

Findings used for the slice:

- No `simfactory` package existed at the base commit.
- `edge/forward.py` is a quasi-static monopole renderer. Amplitude models already present: `offset_reciprocal` and `line_source`. `render_recording` uses one triphasic template and `offset_reciprocal` only. The factory reuses `predicted_amplitude_patterns` and does not rewrite `edge/forward.py`.
- `edge/geometry.py` `linear_probe_um` builds the stylized linear probe; channel count is configurable.
- `edge/types.py` supplies `ElectrodeSite`, `ElectrodeArray`, `Snippet`.
- Real AP detector entry is `scripts/real_detector.py` `detect_real` / `frozen_real_detector`. The MEArec/RTL detector is a different contract and was not mixed into factory smoke numbers.
- Localization lives in `edge/localize/`. The smoke path calls the existing `amplitude` engine. Baseline subtraction follows the Phase 9 pre-event median rule. Localization code was not rewritten.
- `edge/ibl.py` and `edge/ibl_eval.py` load real IBL windows. This slice did not call them and did not download data.
- `edge/phase12/biosim.py` and `edge/phase14/drift_sim.py` need MEArec templates and cached IBL noise. They were not reused.
- `scripts/smoke_mearec.py` needs MEArec/NEURON. It was not run.
- `requirements.txt` pins `MEArec[templates]==1.11.0`. Large dependencies were not installed.
- Existing files under `reports/` were not overwritten.
- `rtl/`, `fpga/`, `formal/`, `viz/`, localization, and decoding were not edited.

Reuse:

- `edge.geometry.linear_probe_um`
- `edge.types.ElectrodeArray` / `ElectrodeSite` / `Snippet`
- `edge.forward.predicted_amplitude_patterns`
- `edge.snippets.extract_snippet`
- `edge.localize.AmplitudeLocalizer`
- `scripts.real_detector.detect_real` and `frozen_real_detector`
- `scripts.detect_spikes.match_events`

## First-slice scope implemented

Implemented `edge/simfactory/` with typed config, seed hierarchy, placeholder priors plus a calibration interface, latent AR(1) state, explicit behavior trajectories, point-process spikes, parameterized waveforms, chunked rendering, noise/drift/defects/optional ADC, ground-truth and manifest output, CLI, tests, and docs.

Out of scope and not started: real IBL/Steinmetz calibration, latent-dynamics comparison, kinematics, stress tests, dashboard.

## Files changed

New:

- `edge/simfactory/__init__.py`
- `edge/simfactory/__main__.py`
- `edge/simfactory/cli.py`
- `edge/simfactory/config.py`
- `edge/simfactory/seeds.py`
- `edge/simfactory/priors.py`
- `edge/simfactory/geometry.py`
- `edge/simfactory/population.py`
- `edge/simfactory/latent.py`
- `edge/simfactory/spikes.py`
- `edge/simfactory/waveforms.py`
- `edge/simfactory/render.py`
- `edge/simfactory/session.py`
- `edge/simfactory/generate.py`
- `edge/simfactory/io.py`
- `edge/simfactory/smoke.py`
- `edge/simfactory/validate.py`
- `edge/simfactory/fixtures/placeholder_priors.json`
- `edge/tests/test_simfactory.py`
- `docs/brain-factory.md`
- `.neurosig-bf-1/builder-report.md`
- `.neurosig-bf-1/validation-synthetic.md`
- `.neurosig-bf-1/runs/` generated demo and acceptance artifacts

No existing tracked source file was modified. HEAD remains detached at `55e564adb7ae03531322602eaadeaa1f335b5b44`. Nothing was committed, pushed, or merged.

## Commands and exit codes

Environment: created worktree `.venv` with `numpy==2.5.4`, `scipy==1.18.1`, `pytest`, `matplotlib==3.11.2`, `h5py==3.16.0`, `pyyaml==6.0.3`. MEArec/NEURON/LFPy were not installed.

| Command | Exit code | Result |
| --- | --- | --- |
| `.venv/bin/python -m unittest edge.tests.test_simfactory -v` | 0 | 14 tests, OK |
| `.venv/bin/python -m unittest edge.tests.test_forward edge.tests.test_localize tests.test_real_detector edge.tests.test_snippets -v` | 0 | 23 tests, OK |
| `.venv/bin/python -m unittest discover -s edge/tests -q` | 0 | 172 tests, OK, 13 skipped |
| `.venv/bin/python -m unittest discover -s tests -q` | 0 | 21 tests, OK |
| `.venv/bin/python -m pytest tests edge/tests/test_simfactory.py edge/tests/test_forward.py edge/tests/test_localize.py edge/tests/test_snippets.py tests/test_real_detector.py -q --tb=no -rs` | 0 | 199 passed, 4 skipped |
| `.venv/bin/python -m edge.simfactory --seed 1 --duration 0.5 --channels 32 --out .neurosig-bf-1/runs/session-seed1 --smoke --validate-fixtures` | 0 | demo session written |
| acceptance measurement script writing `.neurosig-bf-1/runs/acceptance.json` | 0 | checks recorded |

Skipped edge tests: 12 needed cached real windows or geometry; 1 needed scikit-learn, which is not installed here. Skipped pytest real-data tests: 4 `tests/test_phase6_realdata.py` cases with reason `missing dataset`. Those skips are not passes.

Not run: `scripts/smoke_mearec.py` (MEArec not installed), `scripts/run_regression.py` (it writes `reports/regression-summary.json`), FPGA, formal, IBL fetch.

## Demo command

```sh
.venv/bin/python -m edge.simfactory --seed 1 --duration 0.5 --channels 32 --out .neurosig-bf-1/runs/session-seed1 --smoke --validate-fixtures
```

## Generated-session summary

Demo session, seed 1, from `.neurosig-bf-1/runs/demo-seed1.json`:

- Factory `0.1.0-slice1`, calibration status `placeholder`
- 0.5 s, 30 kHz, 32 channels, 15,000 samples, float32 microvolts
- 14 neurons, of which 4 background
- 28 spikes, 23 resolvable
- Regions present: CA1, MOs, TH, VISp
- Amplitude model: `offset_reciprocal`
- Ground-truth checksum: `4b323723bd3f46bb3da02ac8058ac44c4ec0abf221d99b13239aee227e5e420f`
- Trace checksum: `5d68accea1cd55c45c6b8851b521f4cd82c45f1e4b72d580425cb9d7ac2f2a12`
- CLI runtime 0.099 s, process peak RSS 148.2 MB

Acceptance session, seed 11, 0.5 s, 32 channels, 8 resolvable neurons plus 4 background:

- 43 spikes, 34 resolvable
- Ground-truth checksum: `ffe4de9c922fa8faff9f20188ea9a9ee1a57afcbe42437a96898ee7c1f0d205a`
- Trace checksum: `bec3617484ff7d899a49cf9b1a87cbbe27c6293f1559985126832b20c14cea7d`

## Acceptance checks

### 1. Tests

New factory tests passed. Relevant existing tests passed, with the skips listed above.

### 2. Different seeds

Seeds 11 and 29, same 0.5 s / 32-channel config:

- Neuron xyz equal: false
- Latent arousal equal: false
- Spike counts: 43 vs 22
- Spike ids equal: false
- Spike times equal: false
- Trace checksums differ

### 3. Same seed

Seed 11 regenerated:

- Ground-truth checksum match: true
- Trace checksum match: true
- Trace arrays equal: true

### 4. Noise seed only

Override noise seed from 4084673216 to 4084685561, master seed 11:

- Neuron xyz equal: true
- Spike ids, samples, and times equal: true
- Ground-truth checksum match: true
- Trace checksum changed: true (`6249900e3c61bdd93f5bcc7318579880f3d7feb3b44d1a509df2f91781ab9762`)

### 5. Detector smoke

Detector: `scripts.real_detector.detect_real` with `frozen_real_detector(30000)`. These are matches to simulator ground truth, not IBL sorter scores, and not MEArec/RTL detector scores.

Demo seed 1, 0.5 s, 32 ch:

- Detections: 72
- Against resolvable GT: 23 TP, 49 FP, 0 FN, precision 0.319, recall 1.0, F1 0.484
- Against all GT including background: 28 TP, 44 FP, 0 FN, precision 0.389, recall 1.0, F1 0.560
- Mean absolute timing error vs resolvable GT: 0.165 ms

Acceptance seed 11, 0.5 s, 32 ch, `offset_reciprocal`:

- Detections: 87
- Against resolvable GT: 34 TP, 53 FP, 0 FN, precision 0.391, recall 1.0, F1 0.562
- Against all GT: 43 TP, 44 FP, 0 FN, precision 0.494, recall 1.0, F1 0.662

Same seed 11 with `line_source`:

- Detections: 90
- Against resolvable GT: 34 TP, 56 FP, 0 FN, precision 0.378, recall 1.0, F1 0.548

False positives are high on these short placeholder sessions. Recall of 1.0 is against this factory's own spikes, which currently use large placeholder amplitudes.

### 6. Localizer smoke

Method: existing `amplitude` localizer. Error is against simulator ground truth only. Baseline subtraction is pre-event median. Null control is the same times shifted +20 ms.

Demo seed 1:

- Isolated events: 19
- Raw median error: 22.02 µm
- Baseline-subtracted median error: 11.11 µm
- Null baseline-subtracted events: 17; spread 145.10 µm

Acceptance seed 11, `offset_reciprocal`:

- Isolated events: 31
- Raw median error: 21.91 µm
- Baseline-subtracted median error: 17.17 µm
- Null baseline-subtracted events: 30; spread 135.81 µm

Acceptance seed 11, `line_source`:

- Isolated events: 31
- Raw median error: 21.55 µm
- Baseline-subtracted median error: 17.09 µm
- Null spread: 133.67 µm

On the shorter 0.4 s fixture used by `--validate-fixtures`, baseline-subtracted median error was 25.11 µm versus raw 23.68 µm. That fixture did not show a baseline-subtraction improvement.

### 7. Runtime and memory

Measured on this machine:

| Session | Runtime | Trace bytes | tracemalloc peak | Process peak RSS |
| --- | --- | --- | --- | --- |
| CLI demo, 0.5 s, 32 ch, seed 1 | 0.099 s | 1,920,000 | not separately measured | 148.2 MB |
| Acceptance generate, 0.5 s, 32 ch, seed 11 | 0.349 s | 1,920,000 | 6.78 MB | 159.2 MB |
| Chunked 1.0 s, 384 ch, seed 3, chunk 2048 | 2.026 s | 46,080,000 | 138.7 MB | 305.3 MB |

The 384-channel 1.0 s float32 trace is 46.08 MB. A 10 s trace of the same shape would be 460.8 MB by arithmetic on that measured size. A 10 s 384-channel session was not generated.

### 8. Placeholder priors

All 68 numeric priors below are labeled `placeholder`. None were fit to real data.

Region placeholders:

- VISp: composition 0.40, rate mean/std 6.0/2.0 Hz, refractory 2.0 ms, burst gain 1.35, amplitude mean/std 70/15 µV, excitatory fraction 0.80
- CA1: composition 0.25, rate 3.5/1.5 Hz, refractory 2.5 ms, burst gain 1.80, amplitude 85/18 µV, excitatory fraction 0.90
- MOs: composition 0.20, rate 8.0/2.5 Hz, refractory 1.8 ms, burst gain 1.25, amplitude 65/12 µV, excitatory fraction 0.75
- TH: composition 0.15, rate 10.0/3.0 Hz, refractory 1.5 ms, burst gain 1.20, amplitude 60/12 µV, excitatory fraction 0.70
- GLOBAL_FALLBACK: composition 0.0, rate 6.0/2.0 Hz, refractory 2.0 ms, burst gain 1.30, amplitude 70/15 µV, excitatory fraction 0.80

Waveform-class placeholders:

- narrow: width 0.78, asymmetry 0.85, repolarization 0.70, jitter 1 sample
- broad: width 1.18, asymmetry 1.15, repolarization 1.20, jitter 1 sample
- triphasic: width 1.00, asymmetry 1.00, repolarization 1.00, jitter 1 sample

Recording placeholders:

- noise 7.5 µV, common mode 3.0 µV, neighbor corr 0.35
- dead-channel fraction 0.03, noisy-channel fraction 0.06
- gain std 0.05, offset std 4.0 µV
- drift 8.0 µm/s, wobble 2.0 µm
- artifact rate 1.5 Hz, artifact amplitude 25.0 µV

Behavior placeholders:

- trial duration 1.2 s, stimulus onset 0.25 s, choice delay 0.45 s, wheel gain 1.0, lick rate 4.0 Hz

`fit_priors_from_unit_table` exists and raises `NotImplementedError` in this slice.

Scientific assumptions still needing real-data calibration:

- Region firing rates, ISI/refractory/burst statistics, waveform width/asymmetry/amplitude
- Spatial footprints and amplitude-versus-distance behavior
- Noise spectrum, channel covariance, dead/noisy channel rates, gain/offset, drift
- Region composition on a real insertion
- Co-recorded correlation structure
- Mapping from latent factors and behavior to firing rates
- Detector and localizer operating points on factory traces versus real AP

### 9. Fabrication

Numbers above were taken from the commands listed in this report. Checks that could not run are named. No IBL or Steinmetz calibration was attempted.

## Detector and localizer smoke-test results

See acceptance items 5 and 6. Smoke helpers live in `edge/simfactory/smoke.py`. The demo command writes the seed-1 smoke block to `.neurosig-bf-1/runs/demo-seed1.json`.

## Placeholder priors

See acceptance item 8. The generated session manifests also carry `calibration_status: placeholder` and the placeholder warning.

## Limitations

- Placeholder priors only.
- Quasi-static `edge.forward` gains, not biophysics.
- Cartoon linear and Neuropixels-like probes, not fabricated devices and not Allen CCF registration.
- Sparse synaptic coupling is omitted; correlations come from shared latent factors.
- Behavior trajectories are explicit placeholders, not real IBL trials.
- Unobserved region pairs are bridged only through shared latent factors.
- Background units are weaker and farther from the probe; they stay in the spike table with `is_background=true`.
- Detector false-positive rates are high on the short smoke sessions.
- Synthetic localization error is error against factory ground truth only.
- The 10 s / 384-channel case was estimated from a measured 1 s trace size, not generated.
- Real-data tests that need cached IBL windows were skipped.

## Next three phases

1. Calibrate versioned priors on IBL and Steinmetz, with mouse/session/insertion splits and a locked real test set left untouched.
2. Compare latent-dynamics baselines on held-out validation sessions, keeping exact spike identity and the existing forward model.
3. Extend the behavior model toward continuous movement kinematics, without mixing monkey Utah-array waveform priors into the mouse Neuropixels factory.

Stress tests and the dashboard remain later phases.
