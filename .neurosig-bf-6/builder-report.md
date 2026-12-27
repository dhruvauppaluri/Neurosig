# NEUROSIG-BF-6 builder report

This report records what was built, what was measured, and what was not run. It does not mark the dashboard verified.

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

## Files changed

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

`edge/simfactory/generate.py` and the detector, localizer, and decoder implementations were not edited. RTL, FPGA, and formal verification were not edited. BF-1 through BF-5 reports were not overwritten.

## Measured results

Default generator, `generate_session(FactoryConfig(), seed=1)`, measured on this worktree at `1df0d8a` before and after the dashboard code:

- ground-truth checksum `4b323723bd3f46bb3da02ac8058ac44c4ec0abf221d99b13239aee227e5e420f`
- trace checksum `5d68accea1cd55c45c6b8851b521f4cd82c45f1e4b72d580425cb9d7ac2f2a12`
- duration 0.5 s, 28 spikes, calibration status `placeholder`

Dashboard sessions use an explicit duration. A 2.0 s seed-1 placeholder session measured through the running server:

- ground-truth checksum `d3ec03d7acbf9630ffe7d2fa771730fc610990def0cc15535a1ee8a3260c2e55`
- 14 neurons, 151 generated spikes, 310 detections
- precision 0.393, recall 0.971, F1 0.560 against resolvable simulator ground truth
- baseline-subtracted localization median 37.946 µm, p90 113.652 µm
- spike-free null spread 109.684 µm
- factory ridge decode R² on generated `wheel_velocity`: -1.670
- metric reference: simulator ground truth

Reusing seed 1 and duration 2.0 reproduced that checksum. Seed 2 produced `8a336016726adeff25b4c1bda98278c4dc3a591916dd6f95cb91b42d9818f8c9`.

Pause and scrub to 0.25 s left the checksum and F1 unchanged.

Seed 11, duration 0.5 s, measured through the same server:

- baseline F1 0.625, localization median 15.869 µm
- SNR scale 0.25 (noise set to 7.5 / 0.25 µV): F1 0.727, localization median 42.438 µm, trace checksum changed, ground-truth checksum unchanged
- drift speed 80 µm/s: F1 0.721, localization median 49.042 µm, trace checksum changed

The SNR change did not lower F1 on this short session. Localization median error increased. These numbers are simulator-dependent and are not real-data accuracy.

First ground-truth event `gt:0` inspector matched backend xyz and time. Localization for that event reported 10.463 µm with baseline subtraction true.

## Assumptions

- Dashboard default duration is 2.0 s. The factory default remains 0.5 s.
- SNR scale maps to `FactoryConfig.noise_uv = 7.5 / snr_scale` when the user moves SNR away from 1. The 7.5 µV figure is the placeholder recording prior, not a measured noise floor.
- Firing-rate scale, overlap, drift speed, and dead-channel fraction are passed through the existing stress controls only when they differ from the unused defaults.
- Passive maps to placeholder behavior. IBL wheel decision and paw movement map to `behavior_model="kinematics"`.
- Region volumes are envelopes of sampled neuron positions, not atlas meshes.
- Display scale in the static viewer (`0.012` scene units per micrometre) is a visual scale only.
- Flash life of about 0.45 s is a display decay. It does not change spike times or metrics.
- Region glow uses population rate of non-background spikes in a 50 ms window.
- A slow client queue is capped at 8 batches. Flash count per batch is capped at 240.
- The React factory panel reuses the factory API and embeds `/factory/`. The screenshots are of the static dashboard, which can run without `node_modules`.

## Unavailable modes

- Reaching-latent: the existing mouse generator does not produce a reaching-latent trajectory. The dashboard refuses that mode. No reaching trace was invented, and monkey reaching files were not loaded.
- Synthetic versus real validation: not implemented. The locked real test split was not loaded.
- Calibration choices exposed: `placeholder` and `fitted` (the existing `fitted_priors_bf2.json`). Validation mode is not a choice.

## Checks that ran

Python with scipy, from an already present virtualenv (`r2d2-neurosig-bf-1/.venv` and `r2d2-neurosig-bf-2/.venv`). Nothing was installed.

```text
/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest viz.tests.test_factory_dashboard viz.tests.test_factory_server
exit 0 (17 tests)

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-1/.venv/bin/python -m unittest viz.tests.test_factory_dashboard viz.tests.test_factory_server
exit 0 (17 tests)

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-1/.venv/bin/python -m unittest viz.tests.test_schema viz.tests.test_synthetic viz.tests.test_neuropixels viz.tests.test_golden_bridge
exit 0 (16 tests)
```

Node factory display tests, no install:

```text
node --test viz/web/tests/factory.test.mjs
exit 0 (2 tests)
```

Live server API exercise against `python -m viz.sim.factory_server` on 127.0.0.1:8766, using the bf-2 virtualenv, exit 0. That run produced the session numbers above.

Screenshots, exit 0:

```text
google-chrome --headless=new --disable-gpu --no-sandbox --window-size=1600,1000 \
  --virtual-time-budget=8000 \
  --screenshot=.neurosig-bf-6/screenshots/dashboard-compare.png \
  http://127.0.0.1:8766/
```

A second screenshot, `dashboard-truth.png`, was captured after a seek to 0.4 s. The page caption still says compare in that image because the view button state is client-side; the server view was set to truth only for the API call, then the page reloaded into the later compare session. The compare screenshot is the one that matches the on-screen view label.

## Checks that did not run, or did not pass

No packages were installed.

- `viz.tests.test_server`: did not import. Exit 1. `ModuleNotFoundError: No module named 'fastapi'` in the bf-1 virtualenv. FastAPI, uvicorn, and websockets were not installed.
- System Python 3.13 scoring tests: exit 1. `No module named 'scipy'`. Those two tests fail closed instead of skipping. They passed in the virtualenvs that already have scipy.
- `cd viz/web && npm test`: exit 1. `viz/web/tests/anatomy.test.mjs` cannot import `three` because `viz/web/node_modules` is absent. The two new factory tests inside that command passed. This is not a pass for the frontend suite.
- `cd viz/web && npm run build`: exit 127. `tsc: not found`. The React/Vite build did not run.
- Existing React `BrainScene` modes were not opened in a browser. The FastAPI server and the Vite app both need the missing packages. Their Python engine tests that do not import FastAPI did run, as listed above.
- A recorded video demo was not produced. The screenshots above were produced without installing dependencies.

## Branch

`r2d2/neurosig-brain-factory-6` was created from `1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5`. It was not merged. Main and PR #8 were not changed.
