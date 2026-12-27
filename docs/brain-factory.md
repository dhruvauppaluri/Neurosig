# Brain Factory

`simfactory/` samples synthetic mouse Neuropixels sessions with complete ground truth and runs the existing Neurosig
detectors, localizers and decoders on them. It is a test instrument: it says how a method behaves when the answer is
known. It is not a whole brain, not a human model, and not evidence about a recording.

## Run it

```sh
bash scripts/setup.sh                                   # .venv
.venv/bin/python -m simfactory demo                     # generate, detect, localize, print metrics
.venv/bin/python -m simfactory generate --help          # save a session with its checksums
.venv/bin/python -m simfactory verify <session dir>     # regenerate from the manifest and compare checksums

.venv/bin/pip install -r viz/requirements.txt           # dashboard
(cd viz/web && npm install && npm run build)
.venv/bin/uvicorn viz.sim.server:app --port 8000        # then open http://127.0.0.1:8000/factory
```

## What is sampled

| Step | Module | Model |
|---|---|---|
| Probe | `probe.py` | a trajectory from the priors; NP1 384 sites, a 32-site bank, or a linear 32 |
| Neurons | `population.py` | Poisson count per region from density; region, waveform class, position, rate, amplitude, shape, tuning |
| Behaviour | `behavior.py` | passive, IBL-like wheel task, reach (kinematics in `kinematics.py`) |
| Latent state | `latent.py` | OU global factor, OU region factors with a shared part, damped oscillation, arousal |
| Spikes | `spikes.py` | conditional-intensity point process with refractoriness, burst, adaptation, optional coupling |
| Voltage | `waveforms.py`, `recording.py` | templates with spatial decay and propagation, unresolved background units, spatially correlated noise, common-mode noise, drift, dead and noisy sites, artifacts, 10-bit ADC |
| Scores | `evaluate.py`, `report.py` | adapters around the existing detectors, localizers and decoders |

Randomness comes from named streams (`seeds.py`), so a change to one stream leaves the others untouched: a new noise
seed changes the noise and nothing else. A session is a pure function of config, priors digest and seeds. The trace is
rendered in fixed 1 s blocks and is identical for any chunking.

## Frames and units

Probe frame in micrometres: x lateral, y axial from the lowest site, z away from the shank. CCF as (ap, dv, ml) in
micrometres. Amplitude is the trough on the closest site at zero drift, in microvolts. `neuron_snr` is the largest
amplitude over noise SD on live sites; background units and common-mode noise are not in that denominator.

## Priors

A priors file is versioned JSON under `simfactory/priors/`. Every group carries an evidence label: `measured`,
`inferred`, `assumed` or `placeholder`, and `evidence_detail` gives the reason per key.

* `placeholder`: round numbers for development. Not calibrated on anything.
* `ibl_v1`: fitted on calibration mice of the public IBL Brain-Wide Map. Mice are split by a hash of the subject name
  into 97 calibration, 21 validation and 21 locked mice (`reports/simfactory/split_manifest.json`). The locked mice have
  not been read. Mice that earlier phases used are forced into calibration.

Pipeline, in order (the first three need `data/calib-venv` with pandas and pyarrow):

```sh
python -m simfactory.calibrate.splits      # subject split
python -m simfactory.calibrate.fetch       # 18 insertions, about 600 MB, refuses locked ones
python -m simfactory.calibrate.raw_noise   # one raw 1 s AP chunk per insertion, about 150 MB
python -m simfactory.calibrate.extract     # estimators on tables and windows
python -m simfactory.calibrate.fit         # direct estimates with shrinkage
python -m simfactory.calibrate.refine      # match simulated and real estimator outputs, writes ibl_v1.json
python -m simfactory.calibrate.realism     # compare with validation mice
```

`refine` exists because an estimator output is not a simulator parameter. A correlation with PC1 is not a log-rate
loading, and a Kilosort amplitude is not a trough on the peak site. It runs the same estimator on simulated sessions
and moves the parameter until both agree on calibration mice.

## What it shows so far

All numbers are for `ibl_v1` v1.2. Reports are in `reports/simfactory/`.

![Compare mode, 384 channels, seed 7](../reports/simfactory/dashboard-384-compare.png)

* **Realism** (`realism.md`, 6 validation mice). Within the spread between mice: slow Fano factor, short intervals,
  regional correlation, task coefficients, trough-to-peak, footprint length, noise correlation at 100 um. Outside it:
  median rate (3.3 against 2.3 Hz), interval irregularity (too regular), spike amplitude (125 against 98 uV), trough
  width. Version 1.2 was fitted on calibration mice only, but after v1.1 had been compared with these validation mice.
  The locked mice are the only untouched check.
* **Dynamics** (`dynamics.md`). On validation insertions two shared latent factors predict held-out neurons better than
  the task alone in 6 of 6; region factors do not help. The generator still uses region factors, and
  `dynamics_priors.json` is a recommendation that nothing reads yet. SLDS and LFADS were not evaluated.
* **Movement** (`kinematics.md`). The synthetic wheel task decodes above its shift null, more strongly than real IBL
  sessions. Reach and paw modes are at or below the null and should not be used to test decoders.
* **Detection and localization** (`acceptance.md`). F1 0.64 to 0.83 over 8 sessions. The amplitude localizer has 9 to
  14 um median axial error against 69 to 108 um for the spike-free null, but reporting the loudest site does better in
  7 of 8 sessions. Baseline subtraction changes almost nothing here.
* **Stress** (`stress.md`, 440 runs). Signal to noise is what breaks detection. The probe-wide 0.5 ms merge is the
  largest avoidable loss when the probe is busy.
* **Drift.** F1 on 10 s, 32-channel dashboard sessions with seeds 7, 8, 9, 10, 15, 16:

  | drift RMS | F1 per seed |
  |---|---|
  | from priors | 0.643, 0.899, 0.828, 0.785, 0.740, 0.604 |
  | 60 um | 0.552, 0.804, 0.818, 0.780, 0.762, 0.632 |

## Dashboard cost

At 384 channels, rendering plus detection takes about 4.3 s per simulated second in one process with the machine to
itself, and longer with a browser rendering in software on the same cores (10 s took 60 to 85 s). At 32 channels 10 s
takes about 12 s in total. The brain, neurons, raster and metrics fill in as chunks finish. Sessions are limited to
60 s and three are kept. Traces are rendered on demand in 1 s blocks and never sent whole; the browser gets events and
binned data. Smoothness was only checked with software rendering, not on a GPU.

## Limits

* Positions perpendicular to the shank are assumed (half-normal, SD 30 um). A planar probe cannot measure them, and the
  3-D localization errors depend on this choice. Read axial error first.
* The spatial decay is one length per neuron, isotropic, with a single propagation delay. Real footprints are not.
  Length constants come from sorter templates after spatial filtering, which makes footprints look steeper than raw.
* Resolved units follow the yield of the IBL sorter and its quality filter. Neurons that sorter misses are only
  represented by the unresolved background, whose density, amplitude and rate are placeholders.
* Regions that were never recorded together are tied by an assumed shared factor (correlation 0.3).
* Drift is a slow random walk plus an optional ramp, with a depth gradient. There are no sudden jumps.
* The wheel and reach tasks are statistical sketches. The reach mode has no counterpart in the mouse data.
* NLB monkey data is a reference for kinematic decoding only and never enters the mouse priors.
* Synthetic localization error is accuracy against simulator truth. On real data without truth the same methods can only
  show consistency.
