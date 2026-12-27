# NEUROSIG-BF-6 lead specification

## Problem

The verified stress-test commit `1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5` can generate Brain Factory sessions and score the frozen NeuroSig pipeline, but it has no dashboard for watching a synthetic session. Follow-up prompt 5 asks for that dashboard.

## Current architecture

- Base: `1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5` on `r2d2/neurosig-brain-factory-5`. Parent of that commit is the verified kinematics commit `527e677`.
- Generator: `edge/simfactory/generate.py`, `generate_session`. Default behavior is `behavior_model="placeholder"`. Optional kinematics is `FactoryConfig.extra["behavior_model"]="kinematics"`. Stress controls apply only when `extra["stress"]["enabled"]` is true.
- Session fields already present: trace, electrode positions, spikes, neurons, latent trajectory, drift, probe, channels, factory version, calibration status, seeds, priors version, provenance.
- Factory regions in the placeholder priors: VISp, CA1, MOs, TH.
- Placeholder behavior traces include stimulus side and contrast, choice, wheel position and velocity, lick, and pupil. Kinematics adds preparatory and movement latents and paw speed. Paw and pupil units are camera pixels. There is no separate mouse reaching generator.
- Detection smoke path: `edge/simfactory/smoke.py` runs `scripts.real_detector.detect_real` with `frozen_real_detector`.
- Localization smoke path: existing `AmplitudeLocalizer`, with baseline subtraction and a spike-free null control.
- Decoding already used by the factory: `edge.simfactory.dynamics.metrics.ridge_decode`. The edge logistic window decoder is a different task.
- Existing viewer: `viz/`. Modes `synthetic`, `neuropixels`, and `hybrid`. Event schema `viz/schema/neural_event.v1.json`. Server `viz/sim/server.py`, stream `WS /api/v1/events`. Frontend `viz/web`, React Three Fiber, `BrainScene`, `WaveformPanel`.
- The existing surface `viz/web/public/models/brain.glb` is a stylized human-looking mesh from Brain Project / Z-Anatomy / BodyParts3D. It is not a mouse atlas and is not registered to Allen CCF. The README already says mouse CCF stays in metadata and is not treated as human MNI.
- At inspection time, `viz/web/node_modules` was absent, and the calibration virtualenv did not have fastapi, uvicorn, or websockets. Those packages are already declared in `viz/requirements.txt` and `viz/web/package.json`.
- A separate branch, `claude/dreamy-clarke-jsrnvb` at `aa22190`, is based on main `55e564a` and already contains dashboard files. It does not contain `1df0d8a`. It is not the base for this phase.

## Proposed solution

Add a Brain Factory dashboard that reuses the existing `viz/` React Three Fiber viewer and WebSocket path where they fit, and that reads sessions from the existing generator and frozen pipeline. Do not write a second simulator.

The Python Brain Factory remains the source of truth. The dashboard may call `generate_session`, the stress controls, the detector smoke path, the localizer smoke path, and factory `ridge_decode`. It must not change their scientific results.

Primary anatomy is a mouse brain in Allen CCF-style coordinates. Do not present the existing human-looking mesh as a mouse brain. No registered Allen region meshes are in this commit. Use clearly labeled simplified region volumes for VISp, CA1, MOs, and TH, and do not imply atlas registration that was not performed. Keep the existing human-looking mesh available to the existing `synthetic`, `neuropixels`, and `hybrid` modes.

Layout, from the brief:

- Center: interactive 3D mouse brain with a translucent surface, selectable simplified region volumes, probe trajectory and sites, neurons as instanced points, spike flashes labeled as visualization decay, distinct markers for ground-truth position, detector event, and localization estimate, optional drift trail, and orbit, zoom, region isolation, neuron selection, and camera presets.
- Left: seed and Generate New Session; region composition; neuron density, firing-rate scale, SNR, overlap, drift, dead-channel fraction, and noise, using the existing generator and stress controls; behavior mode; playback speed, pause, step, scrub, and live generation; factory version and calibration status.
- Right: inspector for a selected neuron and a selected event, including localization truth versus estimate in micrometers, detector classification, and decoder output where available.
- Bottom: synchronized timelines for raster by region, population rate by region, latent factors, available behavior traces, selected-channel preview or heatmap, and detector events aligned with ground-truth spikes.
- Top: generated spikes, detected events, precision, recall, F1, median and tail localization error against simulator ground truth, decoder performance where applicable, simulation time, playback rate, dropped or late frames, and backend latency.

Three linked views of the same session: Truth, Detector sees, and Compare.

Behavior modes requested by the brief: passive, IBL wheel decision, paw movement, and reaching-latent. Map passive to the default placeholder behavior, and map IBL wheel decision and paw movement to the existing kinematics path where those traces exist. If reaching-latent is not produced by the existing mouse generator, show that mode as unavailable and say why. Do not invent a reaching trace. Do not load monkey reaching files to fill this gap unless they are already a generated factory output, and do not mix monkey reaching with mouse priors.

Synthetic versus real validation mode is marked "later" in the brief. Do not load the locked real test split to build it. If it is not implemented, say so.

Streaming:

- Send the session manifest and neuron table once.
- Stream batched spike and detector events, and downsampled latent, behavior, and region-rate frames, at about display cadence.
- Do not stream every 30 kHz sample for every channel by default. Stream selected-channel previews, envelopes, or heatmap summaries, and fetch full snippets on event selection.
- Use a typed, versioned schema, sequence numbers, simulation timestamps, and bounded buffers. Pause, scrub, reconnect, and a slow client must not grow memory without bound.
- Use GPU instancing for neurons and spike flashes. Cap flash count and aggregate region activity when the spike rate is too high to draw legibly.
- Slow motion and flash decay are display choices. They must not change ground truth or metrics.

Scientific integrity:

- Label simplified anatomy, placeholder priors, and fitted priors accurately. `calibration_status` is `placeholder` or `fitted`.
- Do not draw fake axonal wiring or traveling pulses.
- Region glow must correspond to a stated aggregate, such as population rate in a stated window.
- Every metric must say whether it is against simulator ground truth, spike-sorted real data, or a null control.
- Localization comparisons must show baseline subtraction and the spike-free null control.
- Do not call synthetic localization error real-data accuracy.
- Do not call the simulator a whole brain or a human model.

Keep the default generator output unchanged relative to `1df0d8a`. Do not change detector, localizer, or decoder code.

## Alternatives and trade-offs

- Reuse `viz/` and add a factory view. Preferred. It keeps the existing modes and avoids a second frontend.
- Build a separate dashboard app. Rejected unless reuse would break the existing modes. If a migration is required, explain it and update the existing tests.
- Start from `claude/dreamy-clarke-jsrnvb`. Rejected. That branch is a different lineage from main and is not the verified base.
- Use the human-looking mesh and relabel it. Rejected. The brief requires mouse anatomy, or clearly labeled simplified mouse region volumes.

## Interface contract

- New dashboard endpoints and messages must be versioned. Do not silently change `neural_event.v1` in a way that breaks the existing viewer modes.
- Coordinates sent for the factory view must name their frame and units. Factory neuron and electrode positions are micrometers. Do not reuse the viewer's stylized millimeter display transform as if it were CCF registration.
- A generated session is identified by seed and configuration. The same seed and configuration must reproduce the same ground truth.
- Playback position is a view of an already generated session, or of a session generated in chunks. Scrubbing must not regenerate different ground truth.

## Acceptance criteria

1. Generate a seeded session from the dashboard and watch neurons, probe sites, spikes, latent state, and behavior update together.
2. Pause and scrub without changing ground truth or metrics.
3. Click a neuron and an event. Inspector values must match backend ground truth.
4. Switch Truth, Detector sees, and Compare for the same session.
5. Change the seed and show a new session. Reuse the seed and reproduce it.
6. Change SNR or drift and show the effect on detector and localizer metrics.
7. Keep rendering within a documented neuron and event budget, with no unbounded browser memory growth.
8. Run frontend tests and build, and backend schema and streaming tests. Record commands and exit codes. A skipped test is not a pass. If a check needs a missing dependency, do not install it. Stop and report that the check did not run.
9. Provide screenshots or a short recorded demo, plus the exact run commands.
10. Existing `synthetic`, `neuropixels`, and `hybrid` modes still work, or the migration is explained and their tests are updated.
11. The default generator still matches `1df0d8a`, apart from a generation timestamp.
12. Earlier Brain Factory reports are unchanged. Main and PR #8 are unchanged.

## Out of scope

No merge, no push to main, no write to PR #8, no pull request. Do not rewrite RTL, FPGA, formal verification, localization, or decoding. Do not overwrite BF-1 through BF-5 reports. Do not install dependencies. fastapi, uvicorn, and websockets were missing from the calibration virtualenv, and `viz/web/node_modules` was absent. If the dashboard needs those installed, or any other install, stop and report that instead of installing them. A check that cannot run without an install is not a pass. Do not tune on or load the locked real test split.

## Delivery

Create branch `r2d2/neurosig-brain-factory-6` from `1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5`, commit the dashboard work, and push only that branch.

Write a builder report to `.neurosig-bf-6/builder-report.md`. Separate measured results, assumptions, unavailable modes, and checks that did not run. Do not mark the phase verified.
