# NEUROSIG-BF-4 builder report

Builder: R2D2 through Grok Build.  
Worktree: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-4`  
Base: `c5a9b7fec7c4ceb90a580be158b79b31107f6d60`  
Branch: `r2d2/neurosig-brain-factory-4`  
This report records follow-up prompt 3 kinematics work. It is not a review, and the work is not marked verified.

Kinematics scalars were fit from the calibration split only. Validation sessions were used for comparison. Locked test insertions were not loaded. The default generator remains the slice-1 placeholder behavior path.

Measured tables below come from `.neurosig-bf-4/kinematics_comparison.json`, produced by the final comparison run after camera-window overlap checks were added.

## Repository audit

Inspected before writing code:

- `.neurosig-bf-4/spec.md`, `.neurosig-bf-4/brain-factory-brief.md` follow-up 3, `.neurosig-bf-4/grok-prompt.md`
- `edge/simfactory/latent.py`, `edge/simfactory/spikes.py`, `edge/simfactory/generate.py`
- `edge/simfactory/dynamics/` and `.neurosig-bf-2/calibration/split_manifest.json`
- Cached recordings at `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/data/neuropixels/bf2_calibration/`

The BF-2 cache was readable. The calibration virtualenv at `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv` was used. No large dependency was installed.

The cached IBL sessions contain wheel position and timestamps, lick times, and the trials table. Paw pose and IBL pupil were not in that cache. Pose and pupil tables for calibration and validation IBL sessions were present under `data/neuropixels/bf4_kinematics/ibl/`. NLB train files were present under `data/nlb/`. Locked-test sessions were not downloaded or loaded. NLB held-out test files were not downloaded.

## Default generator

The default path is unchanged. Seed 21, duration 0.25 s, 32 channels, 6 neurons, 2 background units, chunk 512:

| Checksum | Value |
|---|---|
| Ground truth | `df7503a770823eba117a75bca2071c88e7d555300815af2e0c05ed743b7c069b` |
| Trace | `c25b25da54ff3ca6809f37342a74dbd8f2628959ef96d36a9587207d8d49b422` |

Kinematics behavior is selected with `FactoryConfig.extra["behavior_model"] = "kinematics"`. On a 2.5 s seed-21 session, neuron identity, position, and waveform class stayed the same as the default generator, and the spike checksum changed. The default generator was not changed.

## Split and loaded sessions

Split manifest: `.neurosig-bf-2/calibration/split_manifest.json`. Locked test loaded: false.

Analysis window: first 180 s of each loaded session, 50 ms bins. Quality filters match BF-2.

- Calibration sessions loaded: 24
- Validation sessions loaded: 9 (5 IBL, 4 Steinmetz)
- Calibration skip: IBL UCLA035 insertion `6e61f777-90b9-4656-af30-9ed54d426c5a`, no kept units
- Steinmetz sessions listed in the manifest but not downloaded in BF-2 were not loaded

## Units

- IBL wheel position is treated as radians from the ALF convention. Cached `.npy` files have no unit attribute. IBL wheel velocity is rad/s.
- IBL paw speed is camera pixels/s. IBL pupil diameter is camera pixels.
- Every loaded Steinmetz file had wheel `conversion=0.135` and `unit=mm`. Conversion was applied. Steinmetz wheel velocity is mm/s. `starting_time.rate` was about 0.0004, treated as a sample period, so the sample rate is about 2500 Hz.
- IBL rad/s and Steinmetz mm/s were not mixed in one fit. The 31 mm IBL wheel radius was documented and not used to hide the scale difference.
- Steinmetz pupil is NWB eye area, not IBL pixels.

## Fit

IBL calibration fit, 13 sessions:

| Quantity | Value |
|---|---:|
| Preparatory duration | 0.157 s |
| Movement duration | 1.000 s |
| Wheel peak abs | 1.925 rad/s |
| Paw peak abs | 774.7 pixel/s |
| Lick rate | 10.06 Hz |
| Pupil median | 13.10 pixel |
| Population lag used by the generator | 0.0 s |
| Trial duration | 2.0 s, placeholder |
| Stimulus onset | 0.4 s, placeholder |

Steinmetz calibration wheel peak abs median after conversion: 202.1 mm/s. Those sessions were summarized separately.

The fitted movement duration equals the 1.0 s search window used after first movement, so that scalar is censored by the estimator. Measured IBL calibration lags of population rate versus absolute wheel velocity had median about -0.05 to -0.10 s on several sessions, meaning population led wheel. The generator delay was clipped at 0.

## Measured comparisons

Decode is ridge regression of 50 ms binned spikes onto the named velocity, first 70% train and last 30% held out. Structure uses event-aligned means around first movement or generated movement onset, preparatory versus movement phase, and lag.

### Headline decode

| Comparison | Median held-out R² | n |
|---|---:|---:|
| IBL validation wheel velocity | -0.033 | 5 |
| IBL validation paw speed | -0.036 | 5 |
| Steinmetz validation wheel velocity, mm/s | -0.272 | 4 |
| Synthetic kinematics wheel velocity | -0.027 | 3 |
| Synthetic kinematics paw speed | -0.039 | 3 |

IBL validation wheel R² by session: DY_009 0.191, NR_0027 -0.005, NYU-47 -0.054, ibl_witten_19 -0.033, ibl_witten_26 -0.125.  
IBL validation paw R² by session: DY_009 -0.270, NR_0027 -0.085, NYU-47 0.012, ibl_witten_19 -0.036, ibl_witten_26 0.286.

Negative R² means the held-out decode was worse than predicting the held-out mean. BF-3 reported a similar real wheel-decode median of -0.054 on the same validation windows.

### Structure, not only the headline score

IBL validation versus synthetic kinematics sessions:

| Structure quantity | Real IBL validation | Synthetic kinematics |
|---|---:|---:|
| Event-aligned absolute wheel-velocity curve correlation | 0.784 | same comparison |
| Event-aligned population-rate curve correlation | 0.712 | same comparison |
| Lag of population versus absolute wheel velocity, median | -0.05 s | -0.10 s |
| Population preparatory / movement mean ratio, median | 0.814 (n = 4) | 0.985 |

The aligned wheel-speed curves both rise after movement onset. The real curve peaks near onset and then decays. The synthetic curve keeps rising through the fitted 1.0 s movement window. Population-rate curves are correlated, but the synthetic preparatory/movement ratio is closer to 1 than the real IBL ratio.

Real IBL aligned absolute wheel velocity, 50 ms grid from -0.4 s to 0.6 s:  
`0.066, 0.045, 0.037, 0.027, 0.022, 0.019, 0.018, 0.024, 0.254, 1.076, 1.472, 1.400, 1.353, 1.357, 1.399, 1.374, 1.233, 1.198, 1.143, 0.983, 0.835`

Synthetic aligned absolute wheel velocity on the same grid:  
`0.056, 0.054, 0.047, 0.037, 0.037, 0.044, 0.048, 0.049, 0.086, 0.295, 0.599, 0.873, 1.120, 1.347, 1.536, 1.695, 1.814, 1.893, 1.926, 1.913, 1.837`

### Monkey reaching references, kept separate

MC_Maze train NWB, subject Jenkins, Macaca mulatta, Utah arrays in M1 and PMd, delayed maze reaching:

- Hand-speed decode R² 0.361 on NLB val trial bins, fit on NLB train trial bins
- Derived hand-acceleration decode R² 0.082
- Population versus hand-speed lag -0.18 s, correlation 0.410
- Population preparatory/movement ratio 0.999
- Median target-on to move onset 1.010 s
- Force, joint, and muscle fields were not present

Area2_Bump train NWB, subject Han, Macaca mulatta, Utah array in somatosensory area 2, active reaching and passive bump:

- Hand-speed decode R² 0.358
- Derived hand-acceleration decode R² 0.045
- Force decode R² 0.178
- Joint-velocity decode R² 0.245
- Muscle-velocity decode R² 0.254
- Population versus hand-speed lag -0.04 s, correlation 0.408
- Population preparatory/movement ratio 0.706
- Median target-on to move onset 0.304 s
- Hand acceleration was derived from measured hand speed because no `hand_acc` field was present
- Trials labeled `none` were not used for decode

These monkey numbers were not merged into mouse waveform or noise priors. Species, Utah-array modality, brain areas, and reaching tasks differ from mouse Neuropixels IBL wheel decisions.

## Compute cost

Final comparison run:

| Stage | Seconds |
|---|---:|
| Load calibration | 77.35 |
| Fit | 0.16 |
| Load validation | 23.58 |
| Score validation | 1.01 |
| Synthetic spike generation and decode | 29.30 |
| Ground-truth contract | 0.82 |
| NLB | 8.96 |
| Total | 141.19 |
| Peak RSS | 2643 MB |

## Assumptions

- IBL wheel units follow the ALF radian convention because the cached arrays have no unit attribute.
- Paw coordinates are camera pixels. No millimetre conversion was applied.
- Preparatory phase on mouse sessions is stimulus onset to first movement. Movement onset alignment uses `firstMovement_times` on IBL and `response_time` on Steinmetz.
- Synthetic paw, wheel, lick, and pupil traces are generated, not measured recordings.
- Trial duration 2.0 s and stimulus onset 0.4 s stayed at generator defaults.
- NLB decode uses the train/val trial labels inside the downloaded train files. Area2 trials labeled `none` were excluded.
- The default generator remains the comparison baseline. A measured comparison did not require changing that default.

## Signals not run

- IBL NYU-11 pupil: leftCamera `pupilDiameter_smooth` finite fraction 0.0000. Public rightCamera times returned HTTP 404. Pupil was not treated as measured.
- IBL KS094 paw and pupil: leftCamera times start at 180.573 s, after the 180 s spike window ending at 180.001 s. Those traces were not used.
- Steinmetz paw pose: the loaded NWB files have no paw-pose table.
- Measured NLB hand acceleration: no `hand_acc` field. Derived acceleration from hand speed was scored separately and labeled derived.
- MC_Maze force, joint, and muscle: fields not present.
- Locked mouse test split: not loaded.
- NLB held-out test files: not downloaded.

## Failure modes

- Mouse wheel and paw decode R² on validation spikes is near or below zero, including the synthetic kinematics sessions. The kinematics option changes spike drive and event-aligned timing, and it does not by itself produce a strong held-out velocity decode.
- Synthetic wheel speed stays high through the censored 1.0 s movement window, while real IBL wheel speed peaks and decays.
- Synthetic population preparatory/movement ratio is closer to 1 than real IBL validation.
- Steinmetz wheel decode is more negative than IBL, and Steinmetz pupil decode R² was largely negative. Pupil units differ from IBL.
- KS094 camera timestamps do not overlap the default 180 s spike window.
- One calibration insertion had no kept units.

## Files changed

- `edge/simfactory/generate.py`
- `edge/simfactory/kinematics/__init__.py`
- `edge/simfactory/kinematics/__main__.py`
- `edge/simfactory/kinematics/cache.py`
- `edge/simfactory/kinematics/units.py`
- `edge/simfactory/kinematics/signals.py`
- `edge/simfactory/kinematics/load_mouse.py`
- `edge/simfactory/kinematics/load_nlb.py`
- `edge/simfactory/kinematics/simulate.py`
- `edge/simfactory/kinematics/fit.py`
- `edge/simfactory/kinematics/pipeline.py`
- `edge/tests/test_simfactory_kinematics.py`
- `docs/brain-factory.md`
- `.neurosig-bf-4/builder-report.md`
- `.neurosig-bf-4/kinematics_comparison.json`

Existing BF-1, BF-2, and BF-3 reports were not overwritten. Virtualenvs, caches, and downloaded dataset files were not committed.

## Commands

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest edge.tests.test_simfactory_kinematics edge.tests.test_simfactory edge.tests.test_simfactory_dynamics edge.tests.test_simfactory_calibration
```

Exit code 0. Ran 48 tests. OK.

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -u -m edge.simfactory.kinematics --out .neurosig-bf-4
```

Exit code 0. Wrote `.neurosig-bf-4/kinematics_comparison.json`.

Default checksum capture on the unmodified generator, seed 21, duration 0.25 s, exit code 0, matched the values in the Default generator section.

NYU-11 rightCamera HEAD against `https://ibl.flatironinstitute.org/public/angelakilab/Subjects/NYU-11/2020-02-21/001/alf/_ibl_rightCamera.times.npy` returned HTTP 404.
