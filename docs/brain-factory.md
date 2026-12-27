# NeuroSig Brain Factory (slice 1)

The Brain Factory generates seeded synthetic Neuropixels-style sessions with exact ground truth. It is a hierarchical generative simulator of population activity and the recording process. It is not a whole-brain model, not a human-brain model, and not a trained raw-voltage network.

**Default calibration status: placeholder.** The built-in priors in `edge/simfactory/priors.py` are hand-set so the generator can run without real data. Follow-up 1 adds a calibration path that fits versioned priors from IBL and Steinmetz on a calibration split only. Unfitted fields stay labeled placeholders.

## What this slice includes

- Typed configuration and a generated-session contract
- Seed hierarchy: animal, probe, neurons, latent state, spikes, noise, artifacts
- Region-conditioned placeholder priors and a calibration-table interface
- Global and region AR(1) latent factors plus an explicit behavior trajectory
- Point-process spikes with refractory recovery and a short burst-history gain
- Waveform rendering through `edge.forward.predicted_amplitude_patterns`, with both `offset_reciprocal` and `line_source`
- Parameterized triphasic templates (width, asymmetry, repolarization, amplitude)
- Correlated noise, drift, channel gain/offset, dead/noisy channels, common-mode artifacts, optional ADC quantization
- Chunked generation
- Ground-truth arrays and a provenance manifest
- CLI demo, unit tests, and one end-to-end test

## What this slice does not include

- Stress-test campaigns
- Sparse neuron-to-neuron coupling (interface reserved; omitted here)
- RTL, FPGA, formal, localization, or decoding rewrites

## Model sketch

1. A master seed spawns independent child seeds.
2. Placeholder region priors draw a virtual population near a stylized probe.
3. Global and region AR(1) factors evolve through the session. Behavior variables (stimulus side/contrast, choice, wheel position/velocity, licks, pupil) are explicit placeholder trajectories, not real trials.
4. Each neuron fires from a conditional intensity that depends on baseline rate, latent drive, stimulus/movement tuning, refractory recovery, and burst history.
5. Spikes are rendered in chunks. Spatial gains come from the existing forward-model amplitude functions. Peak-channel amplitude is scaled to the neuron amplitude so the two decay models can be swapped.
6. Noise, drift, defects, artifacts, and optional ADC are applied after the spikes.

Same seed reproduces ground truth and the trace checksum. Changing only the noise seed changes the trace and leaves neuron positions and spike identities/times unchanged.

## Honesty rules

- Placeholder priors must be labeled placeholders.
- Synthetic localization error is error against simulator ground truth only.
- Real-data localization without position ground truth is consistency, not accuracy.
- Baseline subtraction and a spike-free null control are required when localization is scored.
- Localizer smoke null times keep a +20 ms shift only when the snippet window (1.0 ms before to 1.5 ms after) contains no ground-truth spike. A shifted window that contains a spike is rejected, and a replacement time at least 3 ms from every ground-truth spike is used instead.
- Do not mix `scripts.real_detector.detect_real` numbers with the MEArec/RTL detector.

## Run

```sh
.venv/bin/python -m edge.simfactory --seed 1 --duration 0.5 --channels 32 --out /tmp/neurosig-bf-session --smoke
```

384-channel chunked path:

```sh
.venv/bin/python -m edge.simfactory --seed 1 --duration 0.2 --channels 384 --chunk-samples 2048 --out /tmp/neurosig-bf-384
```

Tests:

```sh
.venv/bin/python -m unittest edge.tests.test_simfactory
```

## Calibration

```sh
.venv/bin/python -m edge.simfactory.calibration --out .neurosig-bf-2/calibration
```

The pipeline splits by mouse, fits priors from the calibration split only, and compares synthetic sessions with validation sessions. Locked test insertions are listed in the manifest and are not loaded. See `.neurosig-bf-2/builder-report.md` for measured versus placeholder quantities.

## Latent dynamics

Follow-up 2 compares interpretable spike-dynamics models on validation sessions:

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m edge.simfactory.dynamics --out .neurosig-bf-3
```

The default generator remains the slice-1 global and region AR(1) path. Other models can be selected with `FactoryConfig.extra["dynamics_model"]`. See `.neurosig-bf-3/builder-report.md`.

## Movement kinematics

Follow-up 3 adds an optional kinematics behavior path. The default generator stays the slice-1 placeholder behavior so checksums remain comparable to `c5a9b7f`. Select the kinematics path with `FactoryConfig.extra["behavior_model"] = "kinematics"`. Fitted scalars, when provided, go in `FactoryConfig.extra["kinematics_fit"]`.

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m edge.simfactory.kinematics --out .neurosig-bf-4
```

The kinematics generator writes preparatory and movement latent states that drive spikes before the delayed wheel and paw traces. IBL wheel fits stay in rad/s. Steinmetz wheel conversion is applied and recorded separately. Monkey MC_Maze and Area2_Bump reaching data, when loaded, stay separate from mouse waveform and noise priors. See `.neurosig-bf-4/builder-report.md`.

## Adversarial stress tests

Follow-up 4 adds a stress-test suite under `edge/simfactory/stress/`. The default generator path does not read stress controls. Enable them with `FactoryConfig.extra["stress"]` and `"enabled": true`.

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m edge.simfactory.stress --out .neurosig-bf-5
```

The suite sweeps declared factors one at a time, plus three declared combinations, on seeds 21, 5, and 11. It reuses `detect_real` with `frozen_real_detector`, `AmplitudeLocalizer` with baseline subtraction and a spike-free null control, and factory `ridge_decode`. Synthetic scores are simulator-dependent. Synthetic localization error is error against simulator ground truth only. Breaking-point thresholds are evaluation rules declared before the run. See `.neurosig-bf-5/builder-report.md`.

## Dashboard

Follow-up 5 adds a Brain Factory dashboard under `viz/`. The Python generator remains the source of truth. The dashboard calls `generate_session`, the frozen detector and localizer smoke paths, and factory `ridge_decode`.

```sh
python -m viz.sim.factory_server
```

Open http://127.0.0.1:8766/. Coordinates are probe micrometers. Anatomy is a simplified mouse surface with region envelopes, not registered Allen meshes, and not the stylized human-looking `brain.glb`. Reaching-latent mode is unavailable because the mouse generator does not produce that trace. Synthetic-versus-real validation is not implemented, and the locked real test split is not loaded.

The dashboard documents and enforces `NEURON_BUDGET = 256` and `EVENT_BUDGET = 4000`. Rendering draws at most 256 neurons and 4000 raster or timeline events.

## Assumptions that still need real-data calibration

Any field whose `quantity_status` is still `placeholder`, including channel covariance, gain/offset, artifact rates, excitatory fraction, pose, and factory wheel-gain mapping. Latent-factor mapping to firing rates is unchanged from slice 1.

## Limitations

- Quasi-static gains, not biophysics.
- Cartoon probe geometry, not a fabricated device and not Allen CCF registration.
- Unobserved region pairs are bridged only through shared latent factors.
- Background units are weaker and farther from the probe; they remain in the ground-truth spike table and are flagged `is_background`.
- Detector and localizer smoke tests score the factory against its own ground truth.
