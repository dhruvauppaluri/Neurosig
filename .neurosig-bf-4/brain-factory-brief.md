# Neurosig Brain Factory: build prompt

## Recommendation

Use Codex or Claude Code inside the Neurosig repository, not a plain chat model. This needs repository inspection, implementation, tests, and iterative debugging.

Do not ask an agent to build the entire research program in one pass. Use the master prompt below for the first working slice, review its report, then use the follow-up prompts one phase at a time.

## What "training" means here

You are not training one giant neural network to imitate raw voltage. You are building a hierarchical generative simulator with separately calibrated parts:

1. Empirical priors from real recordings: region-specific firing rates, interspike intervals, burstiness, waveform shapes, amplitudes, spatial footprints, noise, drift, and movement relationships.
2. A latent state-space model for changing brain and behavior state: stimulus, choice, wheel or paw movement, arousal, oscillations, adaptation, and region-specific factors.
3. A point-process spike generator: each neuron's instantaneous firing rate depends on latent state, task variables, movement, its own recent spikes, and optionally sparse coupling from other neurons.
4. A recording forward model: neuron positions, waveform templates, Neuropixels geometry, amplitude decay, overlapping spikes, background activity, correlated noise, dead channels, gain and offset differences, drift, artifacts, filtering, and ADC quantization.
5. A validation harness that compares synthetic sessions with locked real sessions and then runs Neurosig detection, localization, and decoding on both.

The learned factory is frozen for a given version. Each seed samples a new virtual animal/session. Inside that session, the latent state evolves over time.

---

## Master prompt: paste this into Codex or Claude Code

```text
You are working in my Neurosig repository. I want you to design and implement the first working slice of a new subsystem called the Neurosig Brain Factory.

GOAL

Build a calibrated generative simulator that can produce unlimited fresh synthetic Neuropixels-style recording sessions with exact ground truth. Each generated session should sample a new virtual mouse/session from distributions learned or calibrated from public mouse recordings, especially IBL and Steinmetz Neuropixels data. The simulator will be used to stress-test Neurosig spike detection, localization, and decoding without repeatedly reusing the same real recordings.

This is not a whole-brain simulation and not a human-brain model. It is a hierarchical mechanistic-statistical generative simulator of the parts of neural population activity and the recording process that can fool my detector, localizer, and decoder.

IMPORTANT REPOSITORY CONTEXT

First inspect the repository before writing code. In particular, understand:
- README.md and SHOWCASE.md
- edge/forward.py
- edge/types.py
- edge/geometry.py
- edge/ibl.py and edge/ibl_eval.py
- edge/localize/
- edge/decode/
- scripts/smoke_mearec.py
- scripts/real_detector.py and scripts/fixed_point_model.py
- existing tests and report conventions

Reuse existing types, geometry, forward-model code, detector interfaces, and test conventions where they fit. Do not rewrite the RTL, FPGA, formal-verification, localization, or decoding systems. Do not overwrite or invalidate existing reports. Preserve the project's honesty rules: synthetic localization accuracy is accuracy only against simulator ground truth; real-data localization without ground truth is consistency, not accuracy. Baseline subtraction and null controls are mandatory because this project previously caught a static-offset localization artifact.

Work on a new branch if the environment supports branches. Do not commit, push, download large datasets, install large dependencies, or spend money without asking me first. Small public metadata checks are fine. If a large IBL/Allen/NLB download is needed, stop and tell me the exact dataset, estimated size, destination, and why it is needed.

SCIENTIFIC MODEL

Implement the architecture as separable, testable components:

1. Session sampler
   - A frozen factory configuration plus an integer seed deterministically samples one virtual session.
   - Use a seed hierarchy so animal, probe, neurons, latent state, spikes, noise, and artifacts can be reproduced independently.
   - Sample session-level variables such as brain-region composition, probe trajectory, insertion angle/depth, channel quality, noise level, drift profile, and task/behavior parameters.

2. Region-conditioned neuron population
   - Every neuron has: neuron_id, brain_region, xyz position in micrometers, cell class or waveform class, baseline firing-rate parameters, refractory/history parameters, waveform template or template parameters, amplitude parameters, and tuning parameters.
   - Priors must be region-conditioned when calibration data supports it, with hierarchical shrinkage or a documented global fallback for sparse regions.
   - Do not pretend IBL recorded all regions simultaneously in one animal. Model co-recorded correlations where observed and bridge unobserved region pairs through shared latent factors. Document this limitation.

3. Latent brain/behavior state
   - Implement a latent state-space process with global factors and region-specific factors.
   - Version 1 may use AR(1)/Ornstein-Uhlenbeck factors, oscillatory components, task-event responses, adaptation, and a movement trajectory. It does not need LFADS, a transformer, or a diffusion model in the first slice.
   - Represent behavior explicitly: stimulus side/contrast or equivalent task variables, choice, wheel position/velocity and/or paw kinematics, lick events, pupil/arousal proxy, and trial timing where applicable.
   - The latent state must evolve within a session. A generated session is not a static bag of independent spikes.

4. Point-process spike generation
   - Each neuron has a time-varying conditional intensity based on baseline rate, region factors, global factors, stimulus/task tuning, movement tuning, and spike-history/refractory effects.
   - Support heterogeneous firing rates, bursting or overdispersion, refractory periods, and correlated population fluctuations.
   - Sparse neuron-to-neuron coupling is optional in version 1; if omitted, document it and design the interface so it can be added.
   - Generate exact spike times and neuron identities as ground truth.

5. Waveform and recording forward model
   - Render spikes onto configurable Neuropixels-like geometry. Support at least the existing 32-channel Neurosig configuration and a path to a full 384-channel probe.
   - Support empirical waveform templates or a parameterized template family with width, asymmetry, repolarization, amplitude, and per-neuron jitter. Do not use one identical template for every neuron.
   - Model spatial footprints and amplitude decay with distance. Support at least two amplitude-decay assumptions so localization is not tested only under the exact forward model it assumes.
   - Add overlapping spikes, unresolved background units/hash, spatially and temporally correlated noise, channel gain/offset differences, dead or noisy channels, common-mode artifacts, slow drift of neurons relative to the probe, and optional ADC quantization/saturation.
   - Generate data in chunks or memory-mapped arrays. A 10-second, 384-channel, 30 kHz float32 trace is about 461 MB, so do not require holding many full sessions in RAM.

6. Ground-truth output contract
   Every generated session must save or return:
   - raw or ADC-quantized trace with units, sample rate, channel IDs, and electrode xyz coordinates
   - ground-truth spike times, sample indices, and neuron IDs
   - neuron table with region, xyz position, cell/waveform class, and key parameters
   - latent-state and behavior time series
   - probe geometry and drift trajectory
   - configuration, factory version, seed hierarchy, and provenance manifest
   - enough metadata to reproduce the session exactly

7. Calibration interfaces
   - Build clean interfaces for fitting priors from IBL/Steinmetz-derived unit tables and waveform/footprint summaries.
   - In this first slice, it is acceptable to use small synthetic fixtures and clearly labeled placeholder priors so the full pipeline runs end to end. Placeholder priors must never be described as calibrated on real data.
   - Separate calibration data, validation data, and locked test data by mouse/session/insertion, never by random spikes or random trials from the same session. Record the split in a manifest.
   - Do not tune the simulator or Neurosig algorithms on the locked real test sessions.

8. Validation harness
   Implement quantitative comparisons between synthetic and real sessions, including as applicable:
   - firing-rate distributions by region
   - interspike-interval distributions, CV, burst fraction, and Fano factor
   - pairwise correlation distributions for co-recorded neurons
   - population-rate fluctuations and dimensionality
   - waveform width/amplitude distributions
   - spatial footprint extent and amplitude-versus-distance behavior
   - noise spectrum, channel covariance, SNR, dead-channel fraction, and drift magnitude
   - stimulus, choice, wheel/paw movement, lick, and pupil relationships
   - detector precision/recall/F1 against synthetic ground truth and against spike-sorted real data, clearly distinguishing the two
   - localization error against synthetic ground truth, plus real-data consistency and spike-free null controls
   - decoder performance on synthetic sessions and held-out real sessions

   Include distribution-distance metrics and plots or tables in a report. Do not claim realism from visual similarity alone.

FIRST IMPLEMENTATION SLICE

In this first pass, implement only a coherent vertical slice:

- a new simfactory package or an equally clean location consistent with the repo
- typed configuration and data contracts
- deterministic session sampling
- region-conditioned placeholder priors with a calibration-data interface
- latent global/region state and behavior trajectory
- point-process spike generation
- waveform rendering through the existing or an extended forward model
- noise, drift, channel defects, and optional ADC quantization
- chunked session generation
- ground-truth and manifest output
- a small command-line demo that generates a short seeded session
- unit tests and one end-to-end integration test
- documentation explaining the model, assumptions, limitations, and how to run it
- a validation report generated from synthetic fixtures, clearly labeled as not yet real-data calibrated

Keep the first slice small enough to review. Prefer NumPy/SciPy and existing dependencies. Do not add PyTorch, JAX, a transformer, LFADS, or a diffusion model unless you first show that the simpler state-space/point-process version cannot meet a stated requirement.

ACCEPTANCE CRITERIA

Before reporting completion:
1. Run the new tests and the relevant existing tests.
2. Generate two sessions with different seeds and show that neuron populations, latent trajectories, spike trains, and traces differ.
3. Regenerate one session with the same seed and prove the ground truth and trace checksum match exactly.
4. Show that changing only the noise seed changes noise without changing neuron positions or ground-truth spike identities/times.
5. Run the existing Neurosig detector or a documented adapter on a generated session and report detection metrics against ground truth.
6. Run at least one existing localization method on generated events and report error against ground truth, with baseline subtraction and a spike-free null control.
7. Report runtime and memory for a short 32-channel session and estimate or measure a chunked 384-channel session.
8. List every placeholder prior and every scientific assumption that still needs real-data calibration.
9. Do not fabricate benchmark results. If a test or data source is unavailable, say so plainly.

DELIVERABLE FORMAT

Start by giving me:
- your repository audit
- the proposed module layout
- the data contracts
- the exact first-slice scope
- any decisions you need from me

Then implement the first slice. Finish with:
- files changed
- commands run and test results
- demo command
- generated-session summary
- detector/localizer smoke-test results
- known limitations
- the next three phases in priority order
```

---

## Follow-up prompt 1: calibrate on IBL and Steinmetz

Use this only after the first slice works.

```text
Extend the Neurosig Brain Factory with real-data calibration from IBL and Steinmetz Neuropixels recordings.

First audit what data already exists in the repo and what the existing IBL code can load. Do not download a large dataset without showing me the exact sessions, fields, estimated size, and storage destination first.

Build a reproducible calibration pipeline that extracts, by brain region where available:
- unit firing-rate distributions
- ISI, CV, burst, and refractory statistics
- waveform width, amplitude, asymmetry, and template variability
- spatial footprint and amplitude-versus-distance summaries
- channel noise, covariance, SNR, dead/noisy channel rates
- drift estimates where available
- stimulus, choice, wheel, lick, pupil, and pose relationships
- pairwise and population correlation summaries for co-recorded units

Split calibration, validation, and locked test sets by mouse/session/insertion. Save a manifest with session IDs, subject IDs, regions, quality filters, exclusion reasons, and split assignment. Use hierarchical shrinkage for sparse regions and report effective sample sizes.

Fit versioned factory priors from the calibration split only. Generate synthetic sessions matched to validation-session region composition and probe geometry. Compare synthetic versus validation distributions quantitatively. Do not touch the locked test split.

Deliver a calibration report that separates:
- directly measured quantities
- inferred quantities
- assumptions
- quantities still using placeholders
- failure modes where synthetic data does not match real data
```

## Follow-up prompt 2: train the latent dynamics model

```text
Improve the Brain Factory latent dynamics using held-out validation.

Start with interpretable baselines:
1. independent inhomogeneous Poisson neurons
2. shared global AR(1) factor
3. global plus region-specific AR(1) factors
4. task/movement-conditioned point-process GLM
5. switching linear dynamical system or GPFA-style latent model if justified

Only after those baselines, evaluate a learned sequence model such as LFADS, a recurrent state-space model, or a modern state-space network. The learned model must generate latent state or firing rates while preserving exact neuron identity, position, waveform, and spike ground truth through the existing forward model. Do not replace the whole simulator with a black-box raw-voltage generator.

Compare models on validation sessions using held-out spike likelihood, firing-rate calibration, ISI statistics, population correlations, dimensionality, movement decoding, and downstream Neurosig detector/localizer performance. Report compute cost and failure modes. Keep the locked real test split untouched.
```

## Follow-up prompt 3: movement-kinematics extension

```text
Extend the Brain Factory behavior model from IBL wheel/paw movement toward continuous limb kinematics.

Use IBL wheel position/velocity, paw pose, licking, and pupil data for the mouse Neuropixels version. Separately evaluate the Neural Latents Benchmark MC_Maze and Area2_Bump datasets as references for motor-population dynamics during reaching: hand position/velocity, and for Area2_Bump also acceleration, force, muscle, and joint variables.

Do not merge monkey Utah-array data into the mouse Neuropixels waveform/noise priors. Use it only to inform or validate latent motor dynamics and movement-decoding structure. Document species, recording modality, brain-area, and task differences.

Generate sessions where latent movement state precedes and drives population activity with realistic preparatory and movement phases. Validate by decoding wheel/paw or hand velocity from synthetic spikes and comparing the structure, not just the headline score, with held-out real data.
```

## Follow-up prompt 4: adversarial stress-test suite

```text
Build a Brain Factory stress-test suite for Neurosig detection, localization, and decoding.

Sweep, one factor at a time and in selected combinations:
- neuron density and firing rate
- spike overlap rate
- waveform similarity
- SNR and correlated noise
- amplitude-decay model mismatch
- probe drift speed and direction
- dead/noisy channels
- gain/offset mismatch
- background hash
- region composition
- movement-related population bursts
- ADC range and quantization

For every condition, generate multiple seeds, run the frozen Neurosig pipeline, and report detector F1, localization error, decoder performance, runtime, and failure examples. Include spike-free null controls and baseline-subtraction checks. Identify the first breaking point for each subsystem and recommend the smallest hardware or algorithm change that addresses it.

Do not tune on the locked real test sessions. Synthetic stress results must be labeled as simulator-dependent.
```

## Rules to keep across every phase

- Split by mouse/session/insertion, not by spike or trial.
- Keep a locked real test set.
- Version every factory prior and generated dataset.
- Record seeds and provenance for every session.
- Separate measured, inferred, assumed, and placeholder quantities.
- Test under forward-model mismatch, not only under the simulator's favorite assumptions.
- Use synthetic data for unlimited stress testing and failure discovery.
- Use held-out real data for final claims.
- Never call real-data localization consistency "accuracy" without ground truth.
- Never call the simulator a whole brain or a human model.

---

## Follow-up prompt 5: Brain Factory dashboard

The generator should have a serious visual frontend, not only files and command-line output. Reuse and evolve the existing `viz/` React Three Fiber viewer and WebSocket event path where practical, but correct its scientific framing for this subsystem: the Brain Factory is mouse Neuropixels/IBL, so the primary anatomy should be a mouse brain in Allen CCF-style coordinates, not the existing stylized human-looking mesh. If registered region meshes are unavailable, use clearly labeled simplified region volumes and never imply atlas registration that was not performed.

```text
Build a Brain Factory dashboard that lets me watch a synthetic Neuropixels session being generated and understand what the simulator, detector, localizer, and decoder are doing in real time.

First inspect the existing viz/ frontend, viz/sim server, event schema, BrainScene, WaveformPanel, and tests. Reuse what fits. Do not break the existing synthetic, neuropixels, and hybrid viewer modes unless you explain the migration and update tests.

DASHBOARD LAYOUT

Center: interactive 3D mouse brain
- translucent mouse-brain surface and selectable brain-region volumes
- Neuropixels probe trajectory and recording sites
- sampled neurons as GPU-instanced points colored by region or cell class
- spike flashes with a short visual decay, clearly labeled as visualization decay rather than biological propagation
- ground-truth neuron position, detector event, and localization estimate shown with distinct markers
- optional drift trail showing neuron/probe relative motion over time
- orbit, zoom, region isolation, neuron selection, and camera presets

Left: session controls
- seed and Generate New Session
- region composition or target insertion
- neuron density, firing-rate scale, SNR, overlap, drift, dead-channel fraction, and noise controls
- task/behavior mode: passive, IBL wheel decision, paw movement, or reaching-latent mode
- playback speed including slow motion, pause, step, scrub, and live-generation mode
- factory version and calibration status: placeholder, IBL-calibrated, or validation mode

Right: inspector
- selected neuron: region, cell/waveform class, true xyz, baseline and current firing rate, recent spikes
- selected event: waveform snippet, channel footprint, peak channel, amplitude, SNR
- localization truth versus estimate and error in micrometers
- detector classification: true positive, false positive, false negative, or unmatched
- decoder output and confidence where available

Bottom: synchronized timelines
- spike raster grouped/colored by region
- population firing rate by region
- latent global and region factors
- stimulus, choice, wheel position/velocity, paw kinematics, licks, and pupil/arousal proxy
- selected raw channels or a channel-by-time heatmap
- detector events aligned with ground-truth spikes

Top: live metrics
- generated spikes, detected events, precision, recall, F1
- median and tail localization error against simulator ground truth
- decoder performance where applicable
- simulation time, playback rate, dropped/late frames, and backend latency

MODES

Implement three linked views:
1. Truth: what the simulator actually generated
2. Detector sees: only information available to Neurosig from the trace
3. Compare: truth, detections, localization estimates, and errors together

Also support Synthetic versus Real validation mode later: matched region composition and summary distributions, with real-data localization labeled consistency rather than accuracy.

STREAMING ARCHITECTURE

- The Python Brain Factory remains the source of truth.
- Send the session manifest and neuron table once.
- Stream batched spike/detector events and downsampled latent/behavior/region-rate frames over WebSocket. Batch at roughly display cadence rather than sending one message per spike.
- Do not stream every 30 kHz sample for every channel to the browser by default. Stream selected-channel previews, envelopes, or heatmap summaries, and fetch full snippets on event selection.
- Use typed/versioned schemas, sequence numbers, simulation timestamps, and bounded ring buffers. The UI must handle pause, scrub, reconnect, and a slow client without unbounded memory growth.
- Use GPU instancing for neurons and spike flashes. Cap visual flash count and aggregate region activity when spike rate exceeds what can be rendered legibly.
- Keep scientific state separate from visual interpolation. Slow motion and flash decay are display choices and must not alter ground truth or metrics.

SCIENTIFIC INTEGRITY

- Label mouse atlas coordinates, simplified anatomy, placeholder priors, and calibrated priors accurately.
- Do not draw fake axonal wiring or traveling pulses unless the underlying model actually represents them.
- Region glow must correspond to a defined aggregate such as population rate in a stated time window.
- Every metric must state whether it is against simulator ground truth, spike-sorted real data, or a null control.
- Baseline subtraction and spike-free null controls must be visible in localization comparisons.

ACCEPTANCE CRITERIA

1. Generate a seeded session from the dashboard and watch neurons, probe sites, spikes, latent state, and behavior update together.
2. Pause and scrub without changing ground truth or metrics.
3. Click a neuron and an event; inspector values must match backend ground truth.
4. Switch Truth, Detector sees, and Compare modes for the same session.
5. Change seed and show a new population/session; reuse the seed and reproduce it.
6. Change SNR or drift and show the effect on detector/localizer metrics.
7. Maintain smooth rendering with a documented neuron/event budget and no unbounded browser memory growth.
8. Run frontend tests/build and backend schema/streaming tests.
9. Provide screenshots or a short recorded demo plus exact run commands.
```