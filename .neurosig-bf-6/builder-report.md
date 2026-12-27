# NEUROSIG-BF-6 builder report

This report records what was built, what was measured, and what was not run. It does not mark the dashboard verified.

Correction 1 updates the dashboard after the FAIL on `0b73beceb41a09d4fc63117164504eba3f652b26`. The earlier seed-1 figures 257 detections, F1 0.560, and localization median 37.946 µm did not reproduce and are not reused here.

## What was built

A Brain Factory dashboard that calls the existing generator and the frozen detector, localizer, and factory ridge decoder. It does not add a second spike simulator and it does not rewrite detection, localization, or decoding.

The existing `synthetic`, `neuropixels`, and `hybrid` viewer modes stay on `neural_event.v1` and `BrainScene`. The factory view uses a new schema, `factory_dashboard.v1`, and does not send factory coordinates through the stylized millimetre transform.

Primary anatomy is a simplified mouse surface plus region envelopes around sampled neurons in `probe_um`. Those volumes are labeled as not Allen CCF registered meshes. `brain.glb` is not used as a mouse brain.

Runnable dashboard, without FastAPI or npm:

```sh
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m viz.sim.factory_server
```

Open http://127.0.0.1:8766/

The same factory routes are also mounted on the existing FastAPI viz server when that server can be imported. That server was not started here because FastAPI is not installed.

Correction 1 changes:

- The behavior-mode select keeps `id="behavior"`. The behavior canvas is `id="behavior-trace"`. `drawTimelines` draws that canvas, then the detector-event timeline, selected-channel preview, and heatmap.
- The stdlib server percent-decodes event and snippet path ids, so `gt%3A0` and `gt:0` resolve to the same event.
- The page still sends `noise_uv`. The dashboard engine applies `snr_scale` to that noise, so the SNR slider changes the generated trace.
- After Truth, Detector sees, and Compare, the raster and event timeline show only the events for the selected view.
- Rendering documents and enforces `NEURON_BUDGET` 256 and `EVENT_BUDGET` 4000.

## Files changed

Original dashboard commit:

- `viz/sim/factory_engine.py` — session generation, playback, scoring, inspection
- `viz/sim/factory_schema.py`
- `viz/sim/factory_server.py` — stdlib HTTP and a small WebSocket implementation
- `viz/sim/factory_ws.py`
- `viz/sim/server.py` — factory routes added; existing `/api/v1` routes kept
- `viz/schema/factory_dashboard.v1.json`
- `viz/tests/test_factory_dashboard.py`
- `viz/tests/test_factory_server.py`
- `viz/web/factory/` — static dashboard used for the screenshots
- `viz/web/src/FactoryApp.tsx`, `factoryApi.ts`, `factoryDisplay.ts`, `main.tsx`, `App.tsx`
- `viz/web/tests/factory.test.mjs`
- `viz/README.md`, `docs/brain-factory.md`
- `.neurosig-bf-6/screenshots/dashboard-compare.png`
- `.neurosig-bf-6/screenshots/dashboard-truth.png`
- `.neurosig-bf-6/builder-report.md`

Correction 1 also updates those dashboard, test, screenshot, README, and report files. `edge/simfactory/generate.py` and the detector, localizer, and decoder implementations were not edited. RTL, FPGA, and formal verification were not edited. BF-1 through BF-5 reports were not overwritten.

## Measured results

Default generator, `generate_session(FactoryConfig(), seed=1)`, checked by `test_default_generator_matches_1df0d8a_checksums`:

- ground-truth checksum `4b323723bd3f46bb3da02ac8058ac44c4ec0abf221d99b13239aee227e5e420f`
- trace checksum `5d68accea1cd55c45c6b8851b521f4cd82c45f1e4b72d580425cb9d7ac2f2a12`

Dashboard seed-1 session, duration 2.0 s, measured through `python -m viz.sim.factory_server --port 18776` after this correction:

- ground-truth checksum `d3ec03d7acbf9630ffe7d2fa771730fc610990def0cc15535a1ee8a3260c2e55`
- trace checksum `03222e1bae511c8a5df7034bee95e6f51c7724052fc47b40b7d472c8784ec4c3`
- 151 generated spikes, 310 detections
- precision 0.332, recall 0.990, F1 0.498 against resolvable simulator ground truth
- baseline-subtracted localization median 13.958 µm, p90 32.245 µm
- spike-free null spread 121.591 µm
- factory ridge decode R² on generated `wheel_velocity`: -1.670
- metric reference: simulator ground truth

The recaptured screenshots show those same top-bar figures, rounded as the page prints them: detections 310, P 0.332, R 0.990, F1 0.498, loc median 13.958 µm, p90 32.245 µm, null spread 121.591 µm.

`GET /api/factory/v1/event/gt:0` and `GET /api/factory/v1/event/gt%3A0` both returned event `gt:0` at t 0.0271 s, neuron 9, xyz `[32.00, 495.37, 0.00]`. A click on the event timeline filled the inspector with those values. Localization for that event reported 10.463 µm with baseline subtraction true.

From the page, seed 1, duration 2.0 s, noise slider 7.5:

- SNR 1.0: trace `03222e1bae51…`, F1 0.498, localization median 13.958 µm, 310 detections
- SNR 0.3: trace `6c9aecc939b7…`, F1 0.551, localization median 40.717 µm, 266 detections
- ground-truth checksum stayed `d3ec03d7acbf…`

These numbers are simulator-dependent and are not real-data accuracy.

## Assumptions

- Dashboard default duration is 2.0 s. The factory default remains 0.5 s.
- SNR scale divides the selected `noise_uv`. When `noise_uv` is omitted, the placeholder recording prior 7.5 µV is the base. The 7.5 µV figure is not a measured noise floor.
- Firing-rate scale, overlap, drift speed, and dead-channel fraction are passed through the existing stress controls only when they differ from the unused defaults.
- Passive maps to placeholder behavior. IBL wheel decision and paw movement map to `behavior_model="kinematics"`.
- Region volumes are envelopes of sampled neuron positions, not atlas meshes.
- Display scale in the static viewer (`0.012` scene units per micrometre) is a visual scale only.
- Flash life of about 0.45 s is a display decay. It does not change spike times or metrics.
- Region glow uses population rate of non-background spikes in a 50 ms window.
- A slow client queue is capped at 8 batches. Flash count per batch is capped at 240.
- Rendering draws at most `NEURON_BUDGET` 256 neurons and `EVENT_BUDGET` 4000 timeline events.
- The React factory panel reuses the factory API and embeds `/factory/`. The screenshots are of the static dashboard, which can run without `node_modules`.

## Unavailable modes

- Reaching-latent: the existing mouse generator does not produce a reaching-latent trajectory. The dashboard refuses that mode. No reaching trace was invented, and monkey reaching files were not loaded.
- Synthetic versus real validation: not implemented. The locked real test split was not loaded.
- Calibration choices exposed: `placeholder` and `fitted` (the existing `fitted_priors_bf2.json`). Validation mode is not a choice.

## Checks that ran

Python with scipy, from an already present virtualenv (`r2d2-neurosig-bf-2/.venv`). Nothing was installed.

```text
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest -v viz.tests.test_factory_dashboard viz.tests.test_factory_server
exit 0 (21 tests)

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest viz.tests.test_schema viz.tests.test_synthetic viz.tests.test_neuropixels viz.tests.test_golden_bridge
exit 0 (16 tests)

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m pytest -q edge/tests
exit 0 (202 passed, 13 skipped)

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m pytest -q tests
exit 0 (170 passed, 4 skipped)
```

Node factory display tests, no install:

```text
node --test viz/web/tests/factory.test.mjs
exit 0 (4 tests)
```

Live server checks against `python -m viz.sim.factory_server --port 18776`, exit 0: session metrics, encoded and unencoded event and snippet routes, headless Chrome drive of generate, pause, view switch, event click, and SNR generate.

Screenshots were recaptured from that running page with headless Chrome over the DevTools protocol. `dashboard-compare.png` shows the compare view at t = 0.459 s. `dashboard-truth.png` shows the truth view at t = 0.459 s.

## Checks that did not run, or did not pass

No packages were installed.

- `viz.tests.test_server`: did not import. Exit 1. `ModuleNotFoundError: No module named 'fastapi'`. FastAPI, uvicorn, and websockets were not installed.
- `python -c "import viz.sim.server"`: exit 1. FastAPI is missing. The FastAPI viz server was not started.
- `cd viz/web && npm test`: exit 1. `viz/web/tests/anatomy.test.mjs` cannot import `three` because `viz/web/node_modules` is absent. The four factory tests inside that command passed. This is not a pass for the frontend suite.
- `cd viz/web && npm run build`: exit 127. `tsc: not found`. The React/Vite build did not run.
- Existing React `BrainScene` modes were not opened in a browser. The FastAPI server and the Vite app both need the missing packages. Their Python engine tests that do not import FastAPI did run, as listed above.
- A recorded video demo was not produced. The screenshots above were produced without installing dependencies.
- Criterion 8 stays unmet while the frontend suite, frontend build, and `viz.tests.test_server` cannot run without an install.

## Branch

`r2d2/neurosig-brain-factory-6` started from `1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5`. Correction 1 starts from `0b73beceb41a09d4fc63117164504eba3f652b26`. It was not merged. Main and PR #8 were not changed.
