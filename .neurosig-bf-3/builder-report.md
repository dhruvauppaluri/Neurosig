# NEUROSIG-BF-3 builder report

Builder: R2D2 through Grok Build.  
Worktree: `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-3`  
Base: `51dafcbf096e4d7b306be67bc50c07f9ff7800a9`  
Branch: `r2d2/neurosig-brain-factory-3`  
This report records follow-up prompt 2 latent-dynamics comparison. It is not a review, and the work is not marked verified.

Dynamics hyperparameters were fit from the calibration split only. Validation sessions were used for comparison. Locked test insertions were not loaded. The current generator, which already has global and region AR(1) factors, is the existing baseline and is not reported as a new result.

Measured tables below come from `.neurosig-bf-3/dynamics_comparison.json`, produced by the final comparison run after a Steinmetz wheel-time bug was fixed.

## Repository audit

Inspected before writing code:

- `.neurosig-bf-3/spec.md`, `.neurosig-bf-3/brain-factory-brief.md` follow-up 2, `.neurosig-bf-3/grok-prompt.md`
- `edge/simfactory/latent.py`, `edge/simfactory/spikes.py`, `edge/simfactory/generate.py`
- `edge/simfactory/calibration/` and `.neurosig-bf-2/calibration/split_manifest.json`
- Existing detector/localizer smoke path in `edge/simfactory/smoke.py`

Cached recordings were readable at `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/data/neuropixels/bf2_calibration/`. The calibration virtualenv at `/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv` was used. No large dependency was installed. No new dataset download was required.

## Split and loaded sessions

Split manifest: `.neurosig-bf-2/calibration/split_manifest.json`. Locked test loaded: false.

Analysis window: first 180 s of each loaded session, 50 ms bins. Quality filters match BF-2.

- Calibration sessions loaded: 24
- Validation sessions loaded: 9 (5 IBL, 4 Steinmetz)
- Calibration skip: IBL UCLA035 insertion `6e61f777-90b9-4656-af30-9ed54d426c5a`, no kept units
- Steinmetz sessions listed in the manifest but not downloaded in BF-2 were not loaded

## Fit

Calibration fit, 24 sessions, 11,097 units:

| Quantity | Value |
|---|---:|
| Independent tau | 0.05 s |
| Independent modulation scale | 0.309 |
| Global AR(1) phi at 50 ms | 0.576 |
| Region AR(1) phi at 50 ms | 0.298 |
| GLM median coefficients `[intercept, stim, choice, wheel, lick]` | `[-2.075, 0.0, -0.0046, 0.0744, 0.0]` |
| GPFA dimension from calibration participation ratio | 6 |

The independent tau equals the bin width because the median lag-1 autocorrelation of 50 ms calibration counts was low. GLM median stimulus and lick coefficients were 0.0. Wheel was the only GLM slope with a clearly nonzero median after the Steinmetz wheel-time fix.

## Measured comparisons

Held-out prediction used the first 70% of each validation window for session-specific intercepts and the last 30% for scoring. Factory hyperparameters stayed frozen from calibration. Homogeneous train-rate Poisson is the null.

Median across 9 validation sessions:

| Model | Held-out loglik / spike | Bits / spike vs homogeneous | Generated rate Wasserstein (Hz) | Generated median CV | Generated pairwise corr | Generated participation ratio | Generated wheel decode R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent inhomogeneous Poisson | -3.591 | -2.515 | 0.437 | 1.027 | 0.00016 | 17.80 | -0.023 |
| Shared global AR(1) | -1.893 | 0.021 | 0.829 | 1.044 | 0.0356 | 10.19 | -0.018 |
| Global + region AR(1) | -1.884 | 0.031 | 0.875 | 1.064 | 0.0362 | 11.25 | -0.017 |
| Task/movement GLM | -1.904 | 0.000058 | 0.367 | 0.996 | 0.0029 | 18.92 | -0.025 |
| GPFA-style FA+AR(1), evaluated after the baseline comparison | -1.851 | 0.071 | 2.302 | 1.116 | -0.0010 | 9.34 | -0.015 |

Validation reference values, same windows:

- Homogeneous held-out loglik / spike median: -1.900
- Pairwise correlation median: 0.0083 (n = 8; one session had fewer than two usable units for the pair statistic)
- Participation ratio median: 22.02
- ISI CV median: 1.391
- Wheel-velocity ridge decode R² median from real held-out spikes: -0.054 (n = 9)

GPFA mean bits/spike versus homogeneous was -0.039 even though the median was 0.071.

The existing generator was not re-scored as a new likelihood model. Downstream smoke used that generator as the existing baseline.

### Downstream detector and localizer

One 1.0 s, 32-channel, seed-11 session per model, fitted BF-2 priors, existing `detect_real` and `AmplitudeLocalizer`. Metrics are against simulator ground truth. Localization used baseline subtraction and a spike-free null control. These are single-seed smoke numbers.

| Model | Spikes | Detector F1 | Precision | Recall | Baseline-subtracted median error (µm) | Null spread (µm) | Isolated events |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing generator | 34 | 0.262 | 0.163 | 0.667 | 24.70 | 132.92 | 21 |
| Independent inhomogeneous Poisson | 38 | 0.316 | 0.198 | 0.786 | 21.66 | 128.74 | 24 |
| Shared global AR(1) | 29 | 0.258 | 0.155 | 0.773 | 11.48 | 107.65 | 22 |
| Global + region AR(1) | 34 | 0.279 | 0.173 | 0.731 | 17.24 | 108.93 | 24 |
| Task/movement GLM | 33 | 0.262 | 0.160 | 0.708 | 12.35 | 122.00 | 21 |
| GPFA-style | 36 | 0.294 | 0.182 | 0.769 | 19.00 | 115.26 | 23 |

Null spreads stayed much larger than the baseline-subtracted errors. That is the required null-control check. These localization numbers are accuracy only against simulator ground truth.

### Compute

Final comparison run:

- Load calibration: 24.77 s
- Fit: 2.10 s
- Load validation: 8.37 s
- Score four baselines: 9.71 s
- GPFA evaluation: 7.09 s
- Downstream smoke: 2.43 s
- Total: 54.46 s
- Peak RSS: 1210 MB

## Assumptions

- A 180 s window and 50 ms bins are sufficient for this comparison. They are not a full-session analysis.
- Validation per-neuron intercepts may be inferred from the validation train window. That is evaluation, not factory fitting.
- Generated comparison sessions used up to 48 units, with baseline rates taken from the validation train window.
- Binned Poisson likelihood ignores refractory structure.
- Generated ISI statistics used Poisson counts placed uniformly inside 50 ms bins, so they are not a substitute for the factory's 1 ms refractory generator.
- GLM covariates were stimulus contrast difference, choice, absolute wheel velocity, and lick counts. IBL pupil and pose were not loaded.
- The default factory path remains `existing_generator`.
- GPFA-style evaluation used linear factor analysis plus AR(1) one-step prediction with numpy/scipy only.
- Movement decoding is a ridge evaluation of generated or held-out spikes. It is not the kinematics phase.

## Metrics that were not run

- Learned sequence models (LFADS, recurrent state-space model, modern state-space network) were not run. The environment has numpy, scipy, h5py, and pyarrow, and does not have torch or scikit-learn. Nothing was installed.
- Locked-test scores were not run, by split policy.
- Full-session likelihood, 1 ms refractory ISI from the factory generator on real validation units, and IBL pupil/pose decoding were not run.
- Real-data detector F1 against sorter spikes was not run. Downstream detection used synthetic ground truth only.
- Real-data localization consistency was not run.

## Failure modes

- Independent inhomogeneous Poisson lost to a homogeneous rate on held-out likelihood. The causal smoother tracked 50 ms count noise.
- Shared global and global+region AR(1) improved held-out likelihood only slightly over the homogeneous null, and their generated pairwise correlations (about 0.036) overshot the validation median (0.0083).
- The task/movement GLM stayed close to the homogeneous null. Median stimulus and lick coefficients were 0. Generated correlations remained near 0.003.
- GPFA-style prediction had the best median held-out likelihood among the evaluated models, but generated rates were farther from validation rates (Wasserstein 2.30 Hz) and generated correlations were near zero. It was evaluated because baseline generated correlations missed the validation median by more than 0.02. It was not adopted as the default generator.
- Wheel decoding from 50 ms population counts was weak: real held-out R² median -0.054, with DY_009 the only clearly positive session (0.191). Generated-spike decode R² values were also near or below zero.
- Generated ISI CVs (about 1.00 to 1.12) were below the validation median CV of 1.391.
- UCLA035 contributed no calibration units.
- A first Steinmetz loader treated the NWB wheel `rate` attribute as hertz. That attribute is a sample period in these files, so the first comparison run had zero Steinmetz wheel velocity. The loader was fixed and the comparison was rerun. Reported numbers are from the rerun.

## Files changed

- `edge/simfactory/dynamics/` (new comparison package)
- `edge/simfactory/latent.py`
- `edge/simfactory/spikes.py`
- `edge/simfactory/generate.py`
- `edge/tests/test_simfactory_dynamics.py`
- `docs/brain-factory.md`
- `.neurosig-bf-3/builder-report.md`
- `.neurosig-bf-3/dynamics_comparison.json`

Existing BF-1 and BF-2 reports were not overwritten. RTL, FPGA, formal verification, localization, and decoding code were not rewritten.

## Commands

```sh
git checkout -b r2d2/neurosig-brain-factory-3 51dafcbf096e4d7b306be67bc50c07f9ff7800a9
# exit 0

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest edge.tests.test_simfactory_dynamics edge.tests.test_simfactory -q
# exit 0, 26 tests OK

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m edge.simfactory.dynamics --out /workspace/exec-infra/worktrees/r2d2-neurosig-bf-3/.neurosig-bf-3
# first attempt exit 1, IndentationError in pipeline.py
# second attempt exit 0, later discarded because Steinmetz wheel times were wrong
# final attempt exit 0, numbers in this report

/workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv/bin/python -m unittest edge.tests.test_simfactory edge.tests.test_simfactory_calibration edge.tests.test_simfactory_dynamics -q
# exit 0, 38 tests OK
```

## Test results

- `edge.tests.test_simfactory`: passed
- `edge.tests.test_simfactory_calibration`: passed
- `edge.tests.test_simfactory_dynamics`: passed
- Combined run: 38 tests, OK

The default generator still reproduces the existing slice path. Locked-test load attempts raise. Each required baseline can generate a session that keeps neuron identity and positions.

## Not done

Kinematics, stress tests, and the dashboard were not started. No merge, no pull request, no push to main.
