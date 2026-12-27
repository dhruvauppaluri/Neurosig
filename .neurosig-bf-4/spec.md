# NEUROSIG-BF-4 lead specification

## Problem

The verified latent-dynamics commit c5a9b7fec7c4ceb90a580be158b79b31107f6d60 compares spike-dynamics models, but the factory behavior path is still the slice-1 placeholder. Follow-up prompt 3 asks to extend that behavior model from IBL wheel and paw movement toward continuous limb kinematics.

## Current architecture

- `edge/simfactory/latent.py` writes placeholder behavior: stimulus, choice, wheel position and velocity, lick, and pupil. Those traces are not fit to real trials.
- `edge/simfactory/spikes.py` uses wheel velocity as a movement term on the default drive. The default generator is `existing_generator`.
- Dynamics comparison lives in `edge/simfactory/dynamics/`. Movement decoding there is a ridge evaluation of wheel velocity. It is not this kinematics phase.
- Split manifest: `.neurosig-bf-2/calibration/split_manifest.json`.
- Cached recordings: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/data/neuropixels/bf2_calibration/`.
- The cached IBL sessions contain wheel position and timestamps, lick times, and the trials table. They do not contain paw-pose or pupil camera tables.
- One inspected Steinmetz file, `sub-Cori_ses-20161214T120000.nwb`, contains wheel position, lick times, and pupil tracking. Do not assume every Steinmetz file has the same behavior groups. Record what was actually loaded.
- No Neural Latents Benchmark MC_Maze or Area2_Bump files were found under `/workspace`.
- Calibration virtualenv: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv`. It has numpy, scipy, h5py, and pyarrow. It does not have scikit-learn, torch, or pandas.
- Known scale issue from the latent-dynamics review: Steinmetz wheel velocity was computed as `diff(position) * sample_rate` without the dataset `conversion` attribute. IBL and Steinmetz wheel scales then differ. Handle units explicitly, or record the mismatch. Do not hide it.

## Proposed solution

Add a kinematics extension under `edge/simfactory/` that keeps the existing forward model. Generated sessions must still carry exact neuron identity, position, waveform, and spike ground truth.

Keep the default generator reproducible against c5a9b7f. Put the kinematics behavior behind an explicit option, such as `FactoryConfig.extra["behavior_model"]`, unless a measured comparison shows the default must change. If the default changes, say so and show the difference.

Mouse Neuropixels behavior:

- Use IBL wheel position and velocity, and licking, from the existing cache where those files exist.
- Paw pose and IBL pupil are not in the cache. Large downloads are allowed. If those signals are downloaded, use only calibration and validation sessions. Do not download or load locked-test sessions.
- If paw pose or pupil cannot be loaded, record that signal as not run and say why. Do not invent a paw or pupil trace and label it as measured.
- Steinmetz wheel, lick, and pupil may be used as additional mouse behavior, with units recorded.

Monkey reference, kept separate:

- Separately evaluate Neural Latents Benchmark MC_Maze and Area2_Bump as references for motor-population dynamics during reaching: hand position and velocity, and for Area2_Bump also acceleration, force, muscle, and joint variables when those fields are present.
- Do not merge monkey Utah-array data into the mouse Neuropixels waveform or noise priors.
- Use the monkey data only to inform or validate latent motor dynamics and movement-decoding structure.
- Document species, recording modality, brain-area, and task differences.
- If a benchmark dataset cannot be obtained, record it as not run and say why.

Generation:

- Generate sessions where a latent movement state precedes and drives population activity, with preparatory and movement phases.
- Fit any estimated kinematics parameters from the calibration split only.
- Compare on validation sessions. Keep the locked real test split untouched.

Validation:

- Decode wheel, paw, or hand velocity from synthetic spikes.
- Compare the structure with held-out real data, not only the headline score. Structure includes the time course around movement onset, the preparatory versus movement phase, and the lag between latent movement and population activity, when the loaded data supports those comparisons.
- If a comparison cannot be computed, record it as not run and say why. Do not invent a score.
- Report compute cost and failure modes.

## Out of scope

Adversarial stress tests and the dashboard. No merge, no push to main, no write to PR #8. Do not open a pull request. Do not rewrite RTL, FPGA, formal verification, localization, or decoding. Do not overwrite existing BF-1, BF-2, or BF-3 reports. Do not install a large dependency.

## Delivery

Create branch `r2d2/neurosig-brain-factory-4` from c5a9b7fec7c4ceb90a580be158b79b31107f6d60, commit the kinematics work, and push only that branch.

Write a builder report to `.neurosig-bf-4/builder-report.md`. Separate measured comparisons, assumptions, signals that were not run, and failure modes. Do not mark the phase verified.
