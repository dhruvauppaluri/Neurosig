# NEUROSIG-BF-5 builder report

Builder: R2D2 through Grok Build.  
Worktree: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-5`  
Base: `527e677eed788a9f545a13ca823c73122c439e8d`  
Branch: `r2d2/neurosig-brain-factory-5`  
This report records follow-up prompt 4 stress-test work. It is not a review, and the work is not marked verified.

All scores below are simulator-dependent. Synthetic localization error is error against simulator ground truth only. It is not real-data localization accuracy. The locked real test split was not downloaded or loaded.

Measured tables come from `.neurosig-bf-5/stress_results.json`, produced by the declared sweep after the thresholds and levels were written into `edge/simfactory/stress/sweeps.py`.

## Repository audit

Inspected before writing code:

- `.neurosig-bf-5/spec.md`, `.neurosig-bf-5/brain-factory-brief.md` follow-up 4, `.neurosig-bf-5/grok-prompt.md`
- `edge/simfactory/generate.py`, `config.py`, `render.py`, `population.py`, `waveforms.py`, `spikes.py`, `smoke.py`, `session.py`
- `edge/simfactory/dynamics/metrics.py` `ridge_decode` and `edge/simfactory/kinematics/pipeline.py`
- `scripts/real_detector.py` and existing factory tests

Reuse:

- Generator: `edge.simfactory.generate.generate_session`
- Detector: `scripts.real_detector.detect_real` with `frozen_real_detector`
- Localizer: existing `AmplitudeLocalizer` smoke path, including baseline subtraction and spike-free null windows
- Decoder: `edge.simfactory.dynamics.metrics.ridge_decode`

Detection, localization, decoding, RTL, FPGA, and formal verification were not rewritten. The dashboard was not started. BF-1, BF-2, BF-3, and BF-4 reports were not overwritten. The calibration virtualenv at `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv` was used. No large dependency was installed. No dataset was downloaded.

## Default generator

The default path does not read stress controls. Seed 21, duration 0.25 s, 32 channels, 6 neurons, 2 background units, chunk 512, after the stress hooks were added:

| Checksum | Value |
|---|---|
| Ground truth | `df7503a770823eba117a75bca2071c88e7d555300815af2e0c05ed743b7c069b` |
| Trace | `c25b25da54ff3ca6809f37342a74dbd8f2628959ef96d36a9587207d8d49b422` |

These match the kinematics-commit checksums. A disabled `extra["stress"]` dict also left those checksums unchanged. Stress controls apply only when `FactoryConfig.extra["stress"]["enabled"]` is true.

Generated sessions kept neuron identity, xyz position, waveform class, and exact spike times and neuron IDs.

## Declared evaluation rules

These rules were fixed before scoring and were not changed after the results:

- Seeds: 21, 5, 11
- Session length for the sweep: 4.0 s, 32 channels, placeholder priors
- Detector breaking point: median F1 against resolvable simulator ground truth falls by at least 0.10 absolute
- Localization breaking point: median baseline-subtracted error against simulator ground truth rises by at least 20 µm
- Decoder breaking point: median `ridge_decode` R² falls by at least 0.10 absolute
- Ordering: first severity level, from that factor's baseline outward
- Decoder target for every condition: generated `wheel_velocity`
- Decode bins: 50 ms, first 70% train, last 30% held out
- Null window: `[t - 1.0 ms, t + 1.5 ms)` must contain no ground-truth spike

Detector F1 against all spikes, including background units, is also reported. Breaking points use the resolvable-spike F1.

## Measured results

Suite runtime: 477.23 s. Sessions scored: 150. Failed sessions: 0. Null windows containing a ground-truth spike: 0.

Baseline across seeds, default generator at 4.0 s:

| Metric | Median |
|---|---:|
| Detector F1 vs resolvable ground truth | 0.562 |
| Detector F1 vs all ground truth | 0.617 |
| Raw localization error, µm | 20.52 |
| Baseline-subtracted localization error, µm | 20.13 |
| Decoder R² on `wheel_velocity` | -0.592 |
| Runtime, s | about 1.8 |

Baseline seed detail, detector / localization / decoder:

| Seed | F1 resolvable | Precision | Recall | Bsub error µm | Null spread µm | R² |
|---|---:|---:|---:|---:|---:|---:|
| 21 | 0.527 | 0.357 | 1.000 | 20.13 | 141.5 | -0.592 |
| 5 | 0.595 | 0.425 | 0.994 | 20.28 | 120.4 | -0.116 |
| 11 | 0.562 | 0.390 | 1.000 | 15.22 | 106.4 | -0.609 |

The spike-free null control produced localization estimates whose baseline-subtracted spread stayed above 100 µm on the baseline seeds. That spread is a null-control diagnostic, not a real-data accuracy figure.

### One-factor sweeps

Each cell is the median across seeds 21, 5, and 11.

#### Neuron density and firing rate

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| baseline, 10 neurons, rate ×1.00 | 0.562 | 20.13 | -0.592 |
| 16 neurons, rate ×1.25 | 0.688 | 20.45 | -1.028 |
| 24 neurons, rate ×1.50 | 0.768 | 17.76 | -1.384 |
| 40 neurons, rate ×2.00 | 0.886 | 18.63 | -0.963 |

Detector and localization: no breaking point in the swept range.  
Decoder: first breaking point at `n16_rate1.25`.

#### Spike overlap rate

Measured median resolvable overlap within 1.0 ms: baseline 0.112, overlap_0.15 0.338, overlap_0.35 0.519, overlap_0.60 0.734.

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| baseline | 0.562 | 20.13 | -0.592 |
| overlap_0.15 | 0.571 | 19.58 | -0.515 |
| overlap_0.35 | 0.587 | 19.11 | -1.081 |
| overlap_0.60 | 0.568 | 19.41 | -0.449 |

Detector and localization: no breaking point in the swept range.  
Decoder: first breaking point at `overlap_0.35`. The later `overlap_0.60` median recovered above that first crossing. The rule still records the first crossing.

#### Waveform similarity

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| baseline | 0.562 | 20.13 | -0.592 |
| similarity_0.35 | 0.560 | 20.40 | -0.592 |
| similarity_0.70 | 0.560 | 20.63 | -0.592 |
| similarity_1.00 | 0.557 | 20.37 | -0.592 |

No breaking point was found in the swept range for any subsystem. Decoder R² is unchanged because this factor changes waveforms, not spike times.

#### SNR and correlated noise

Correlated noise stayed on. `noise_uv` was raised from the prior 7.5.

| Level | F1 resolvable | Precision, seed 21 | Recall, seed 21 | Bsub error µm | Decoder R² |
|---|---:|---:|---:|---:|---:|
| baseline | 0.562 | 0.357 | 1.000 | 20.13 | -0.592 |
| noise_12 | 0.596 | 0.395 | 0.996 | 26.73 | -0.592 |
| noise_20 | 0.628 | 0.442 | 0.988 | 33.03 | -0.592 |
| noise_32 | 0.667 | 0.515 | 0.946 | 48.21 | -0.592 |

Detector F1 rose as noise rose. On seed 21, precision rose and recall stayed high.  
Localization: first breaking point at `noise_32`. Median error rose by 28.08 µm.  
Decoder: no breaking point. Spike times did not change.

#### Amplitude-decay model mismatch

`AmplitudeLocalizer` kept its offset-reciprocal prediction.

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| offset_reciprocal | 0.562 | 20.13 | -0.592 |
| line_source | 0.563 | 19.75 | -0.592 |

No breaking point was found in the swept range.

#### Probe drift speed and direction

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| baseline random drift | 0.562 | 20.13 | -0.592 |
| 20 µm/s, +direction | 0.560 | 20.25 | -0.592 |
| 40 µm/s, +direction | 0.566 | 19.41 | -0.592 |
| 40 µm/s, −direction | 0.568 | 18.85 | -0.592 |
| 80 µm/s, +direction | 0.559 | 19.90 | -0.592 |

No breaking point was found in the swept range.

#### Dead and noisy channels

| Level | Dead / noisy counts | F1 resolvable | Bsub error µm | Decoder R² |
|---|---|---:|---:|---:|
| baseline | 1 / 2 | 0.562 | 20.13 | -0.592 |
| dead 0.10, noisy 0.10 | 3 / 3 | 0.548 | 25.74 | -0.592 |
| dead 0.20, noisy 0.15 | 6 / 5 | 0.283 | 37.56 | -0.592 |
| dead 0.35, noisy 0.25 | 11 / 8 | 0.166 | 39.44 | -0.592 |

Detector: first breaking point at `dead0.20_noisy0.15`. Seed 21 at that level had F1 0.260, 1467 false positives, and 0 false negatives.  
Localization error rose by 17.43 µm at `dead0.20_noisy0.15` and by 19.31 µm at `dead0.35_noisy0.25`. Neither rise reached 20 µm, so no localization breaking point was found in this sweep.  
Decoder: no breaking point.

#### Gain and offset mismatch

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| baseline | 0.562 | 20.13 | -0.592 |
| gain_std 0.12, offset 8 | 0.563 | 23.85 | -0.592 |
| gain_std 0.25, offset 16 | 0.556 | 28.99 | -0.592 |
| gain_std 0.40, offset 30 | 0.538 | 31.62 | -0.592 |

Localization error rose by 11.49 µm at the hardest level. No breaking point was found in the swept range for any subsystem.

#### Background hash

| Level | F1 resolvable | F1 all spikes | Bsub error µm | Decoder R² |
|---|---:|---:|---:|---:|
| 4 background units | 0.562 | 0.617 | 20.13 | -0.592 |
| 8 | 0.546 | 0.632 | 19.98 | -0.634 |
| 16 | 0.523 | 0.660 | 19.03 | -0.590 |
| 32 | 0.490 | 0.692 | 19.03 | -1.958 |

Resolvable F1 fell by 0.071 at 32 background units, short of 0.10.  
Decoder: first breaking point at `background_32`.

#### Region composition

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| baseline mixed | 0.562 | 20.13 | -0.592 |
| VISp only | 0.533 | 18.48 | -2.758 |
| CA1 only | 0.429 | 16.60 | -2.446 |
| MOs only | 0.598 | 16.42 | -2.021 |
| TH only | 0.625 | 17.92 | -1.578 |

Detector: first breaking point at `ca1_only`.  
Decoder: first breaking point at `visp_only`.  
Localization: no breaking point in the swept range.

#### Movement-related population bursts

| Level | F1 resolvable | Bsub error µm | Wheel R² | Paw R², kinematics only |
|---|---:|---:|---:|---|
| placeholder behavior | 0.562 | 20.13 | -0.592 | not generated |
| kinematics | 0.558 | 18.62 | -0.368 | seed 21 -0.347, seed 5 -0.311, seed 11 -0.545 |

No breaking point was found in the swept range. Kinematics wheel R² improved relative to the placeholder baseline and remained negative. One baseline seed, seed 5, took 92.79 s; the other two took about 2–4 s. The median runtime stayed near the other factors.

#### ADC range and quantization

| Level | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| ADC off | 0.562 | 20.13 | -0.592 |
| 16-bit, ±135 µV | 0.562 | 20.13 | -0.592 |
| 12-bit, ±135 µV | 0.563 | 20.13 | -0.592 |
| 10-bit, ±135 µV | 0.561 | 19.99 | -0.592 |
| 8-bit, ±80 µV | 0.557 | 20.15 | -0.592 |

No breaking point was found in the swept range.

### Declared combinations

| Combination | F1 resolvable | Bsub error µm | Decoder R² |
|---|---:|---:|---:|
| low SNR with correlated noise: `noise_uv=32`, correlated noise on, common-mode ×2 | 0.633 | 44.71 | -0.592 |
| drift with dead channels: 80 µm/s, dead 0.35, noisy 0.25 | 0.167 | 41.57 | -0.592 |
| spike overlap with waveform similarity: overlap 0.60, similarity 1.00 | 0.568 | 19.37 | -0.449 |

These combinations were declared before scoring. Breaking-point rules apply to the one-factor sweeps.

### Baseline subtraction

Every condition recorded raw and baseline-subtracted localization error. On the baseline, median raw error was 20.52 µm and median baseline-subtracted error was 20.13 µm. On `noise_32`, those medians were 50.12 µm and 48.21 µm. The reported localization breaking point uses the baseline-subtracted path.

### First breaking point by subsystem

Using the declared factor order:

- Detector: `dead_and_noisy_channels` at `dead0.20_noisy0.15`
- Localization: `snr_and_correlated_noise` at `noise_32`
- Decoder: `neuron_density_and_firing_rate` at `n16_rate1.25`

## Recommendations

These are recommendations only. They were not implemented. No approved hardware/software interface was changed.

- Detector: the smallest change that addresses the first detector breaking point is a dead-channel and noisy-channel mask, or a per-channel noise gate, before `detect_real` merges events. The measured failure at `dead0.20_noisy0.15` was a false-positive flood with recall still near 1.
- Localization: the smallest change that addresses the first localization breaking point is an SNR-weighted amplitude estimate, or a requirement that the peak-channel amplitude exceed a noise-scaled floor, inside the existing `AmplitudeLocalizer` path. Median error crossed the 20 µm rule at `noise_32`.
- Decoder: the smallest change that addresses the first decoder breaking point is stronger ridge regularization, or a held-out check that drops units with near-zero training variance, when unit count and rate rise. The factory decoder already uses ground-truth synthetic spikes, so this breaking point is a decode-stability result, not a detector result. Baseline held-out R² was already negative.

## Assumptions

- Placeholder priors were used. They are not calibrated on real recordings.
- Sweep sessions were 4.0 s so `ridge_decode` had 80 bins at 50 ms. The default generator checksum check stayed on the 0.25 s contract session.
- `n_neurons=10` is the default 32-channel count. The density baseline set that count explicitly.
- Overlap, waveform similarity, rate scale, drift speed and direction, dead/noisy fractions, gain/offset scales, and correlated-noise scale were added only behind the explicit stress setting.
- Decoder scores use ground-truth synthetic spikes, not detector output. Recording-only factors therefore leave decoder R² unchanged.
- Region-composition order after the mixed baseline was VISp, CA1, MOs, TH.
- Kinematics sessions used the generator's unfitted kinematics defaults. No new kinematics fit was loaded.
- Breaking-point thresholds are evaluation rules, not measured properties of NeuroSig.

## Factors not run

None. Every factor named in the spec could be varied with existing knobs or with a stress setting that the default path does not use. No sweep was invented after the fact.

## Failure modes

- Dead and noisy channels produced the detector collapse: F1 0.283 at 6 dead and 5 noisy channels, with thousands of false positives and recall still near 1.
- CA1-only composition dropped median resolvable F1 to 0.429. Seed 21 at that level had 363 false positives and 0 false negatives.
- Localization error rose with noise and crossed the 20 µm rule at `noise_uv=32`. The low-SNR combination reached a similar error, 44.71 µm.
- Dead-channel localization error rose, but the one-factor sweep stayed 0.69 µm short of the 20 µm rule at the hardest level. The drift-plus-dead-channel combination reached 41.57 µm.
- Decoder held-out R² was negative on the baseline and on every scored seed in the failure-example log. Density, overlap, background hash, and region composition moved that already-negative score across the 0.10 rule.
- Spike-free null estimates remained widely spread, above 100 µm on the baseline seeds. The null windows themselves contained no ground-truth spike.
- Raising noise increased detector F1 in this simulator. That measured result should not be read as evidence that lower SNR helps a real detector.
- One movement-baseline seed ran for 92.79 s. The other seeds in that level did not.

## Files changed

- `edge/simfactory/generate.py`
- `edge/simfactory/render.py`
- `edge/simfactory/stress/__init__.py`
- `edge/simfactory/stress/__main__.py`
- `edge/simfactory/stress/controls.py`
- `edge/simfactory/stress/evaluate.py`
- `edge/simfactory/stress/pipeline.py`
- `edge/simfactory/stress/sweeps.py`
- `edge/tests/test_simfactory_stress.py`
- `docs/brain-factory.md`
- `.neurosig-bf-5/builder-report.md`
- `.neurosig-bf-5/stress_results.json`
- `.neurosig-bf-5/spec.md`
- `.neurosig-bf-5/brain-factory-brief.md`
- `.neurosig-bf-5/grok-prompt.md`
- `.neurosig-bf-5/launch-prompt.md`

Virtualenvs, caches, and downloaded dataset files were not committed.

## Commands

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest edge.tests.test_simfactory_stress edge.tests.test_simfactory_kinematics edge.tests.test_simfactory
```

Exit code 0. Ran 36 tests. OK. This run was before the full sweep.

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -u -m edge.simfactory.stress --out .neurosig-bf-5
```

Exit code 0. Runtime 477.23 s. Wrote `.neurosig-bf-5/stress_results.json`.

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest edge.tests.test_simfactory_stress edge.tests.test_simfactory edge.tests.test_simfactory_kinematics edge.tests.test_simfactory_dynamics edge.tests.test_simfactory_calibration
```

Exit code 0. Ran 57 tests. OK.

Default checksum capture after the generator hooks, seed 21, duration 0.25 s, exit code 0, matched the values in the Default generator section.
