# Brain Factory

`simfactory/` samples synthetic mouse Neuropixels sessions with complete ground truth and runs the existing Neurosig
detectors, localizers and decoders on them. It is a test instrument: it says how a method behaves when the answer is
known. It is not a whole brain, not a human model, and not evidence about a recording.

## Run it

```sh
bash scripts/setup.sh                                   # .venv
.venv/bin/python -m simfactory demo                     # generate, detect, localize, print metrics
.venv/bin/python -m simfactory generate --help          # save a session with its checksums
.venv/bin/python -m simfactory verify <session dir>     # regenerate from the manifest and compare

.venv/bin/pip install -r viz/requirements.txt           # dashboard
(cd viz/web && npm install && npm run build)
.venv/bin/uvicorn viz.sim.server:app --port 8000        # then open http://127.0.0.1:8000/factory
```

## What is sampled

| Step | Module | Model |
|---|---|---|
| Probe | `probe.py` | a trajectory from the priors; NP1 384 sites, a 32-site bank, or a linear 32 |
| Neurons | `population.py` | Poisson count per stretch of probe from density; region, waveform class, position and tuning are drawn; with `ibl_v3`, rate, amplitude and shape come together from one real unit |
| Behaviour | `behavior.py`, `motor.py` | passive, IBL-like wheel task, reach and paw with 2-D direction tuning and a preparatory signal |
| Latent state | `latent.py` | a fast and a slow field over depth, so nearby neurons share more than distant ones, plus a slow signed factor (`task_local`, `ibl_v3`); two shared factors (`task_shared2`, `ibl_v2`) and the older global-plus-region model can still be selected |
| Spikes | `spikes.py` | conditional-intensity point process with refractoriness, burst, adaptation, fast and slow private rate fluctuations, optional coupling |
| Voltage | `waveforms.py`, `footprint.py`, `recording.py` | templates with spatial decay, an irregular gain field, widening with distance and propagation, unresolved background units, spatially correlated noise, common-mode noise, drift, dead and noisy sites, artifacts, 10-bit ADC |
| Scores | `evaluate.py`, `report.py` | adapters around the existing detectors, localizers and decoders |

Randomness comes from named streams (`seeds.py`), so a change to one stream leaves the others untouched: a new noise
seed changes the noise and nothing else. A session is a pure function of config, priors digest and seeds. The trace is
rendered in fixed 1 s blocks and is identical for any chunking. Checksums are exact on one processor type. On another,
spikes, neurons and events are the same, continuous values differ in about the 16th digit, and up to 1 in a million voltage
samples is one ADC code away (measured with and without AVX-512). `verify` accepts that and nothing more.

## Frames and units

Probe frame in micrometres: x lateral, y axial from the lowest site, z away from the shank. CCF as (ap, dv, ml) in
micrometres. Amplitude is the trough on the closest site at zero drift, in microvolts; with an irregular footprint another
site can be larger, and `neuron_snr` and the true channel follow the largest one. `neuron_snr` is the largest
amplitude over noise SD on live sites; background units and common-mode noise are not in that denominator.

## Priors

A priors file is versioned JSON under `simfactory/priors/`. Every group carries an evidence label: `measured`,
`inferred`, `assumed` or `placeholder`, and `evidence_detail` gives the reason per key.

* `placeholder`: round numbers for development. Not calibrated on anything.
* `ibl_v3` (default of the viewer and of `python -m simfactory`): fitted on 74 calibration mice instead of 12. Probe paths and unit densities are those of these mice.
  Rate, waveform, amplitude and footprint length come from whole real units. Shared activity falls off with distance along
  the probe. History, private fluctuations, shared activity and task gains are fitted together on whole sessions.
* `ibl_v2`: frozen. Starts from `ibl_v1` and replaces what the realism report showed to be wrong. Same calibration mice as
  `ibl_v1`.
* `ibl_v1`: frozen, still reproducible. Fitted on calibration mice of the public IBL Brain-Wide Map. Mice are split by a hash of the subject name
  into 97 calibration, 21 validation and 21 locked mice (`reports/simfactory/split_manifest.json`). Ten locked mice
  were used once for the final check. Mice that earlier phases used are forced into calibration.

Pipeline of `ibl_v1` and `ibl_v2`, in order (the first three need `data/calib-venv` with pandas and pyarrow):

```sh
python -m simfactory.calibrate.splits      # subject split
python -m simfactory.calibrate.fetch       # 18 insertions, about 600 MB, refuses locked ones
python -m simfactory.calibrate.raw_noise   # one raw 1 s AP chunk per insertion, about 150 MB
python -m simfactory.calibrate.extract     # estimators on tables and windows
python -m simfactory.calibrate.fit         # direct estimates with shrinkage
python -m simfactory.calibrate.refine      # match simulated and real estimator outputs, writes ibl_v1.json
python -m simfactory.dynamics.shared_study      # two shared factors: size, spread, time course
python -m simfactory.calibrate.history_fit      # spike timing: quantiles of 7 statistics in 3 rate ranges
python -m simfactory.calibrate.footprint_study  # how irregular real footprints are
python -m simfactory.calibrate.refine_v2        # writes ibl_v2.json, about 25 min on 4 cores
python -m simfactory.calibrate.realism     # compare with validation mice
python -m simfactory.calibrate.final_check --rehearse    # the one-time locked evaluation, on validation mice
```

Pipeline of `ibl_v3`, which starts from `ibl_v2`:

```sh
.venv/bin/python -m simfactory.calibrate.extended select                    # one insertion per mouse, names the test mice
data/calib-venv/bin/python -m simfactory.calibrate.extended fetch           # about 2 GB
data/calib-venv/bin/python -m simfactory.calibrate.extended extract
data/calib-venv/bin/python -m simfactory.calibrate.extended trajectories
.venv/bin/python -m simfactory.calibrate.refine_v3 shapes                   # about 15 min on 4 cores
.venv/bin/python -m simfactory.calibrate.refine_v3 fit                      # about 1 h per call; continues from its last state
data/calib-venv/bin/python -m simfactory.calibrate.realism_v3 --develop     # six validation mice, may be repeated
data/calib-venv/bin/python -m simfactory.calibrate.realism_v3 --open-test-mice   # done once, refuses a second run
```

Set `OPENBLAS_NUM_THREADS=1` for all of them. The fit took seven calls while the model was still changing;
`refine_v3.json` keeps every step.

`refine` exists because an estimator output is not a simulator parameter. A correlation with PC1 is not a log-rate
loading, and a Kilosort amplitude is not a trough on the peak site. It runs the same estimator on simulated sessions
and moves the parameter until both agree on calibration mice.

## What it shows so far

Reports are in `reports/simfactory/`.

![Compare mode, 384 channels, seed 7](../reports/simfactory/dashboard-384-compare-ibl_v3.png)

* **Final check of `ibl_v3`** (`final_check_v3.md`, 9 mice never opened before, one run after everything was committed).
  Distance of a statistic is the Wasserstein distance over the interquartile range of the real units, averaged over 18
  statistics.

  | | `ibl_v1` | `ibl_v2` | `ibl_v3` | other real mice |
  |---|---|---|---|---|
  | mean distance | 0.325 | 0.200 | 0.183 | 0.114 |
  | error of the covariance between neurons, by distance and lag | not computed | 0.036 | 0.013 | 0.014 |

  * **The overall gain over `ibl_v2` is not established.** The 95 % interval of the difference is -0.041 to +0.018, and
    `ibl_v3` is closer in 10 of 18 statistics.
  * Clearly closer: ISI CV (0.11 against 0.30), local variation (0.07 against 0.23), both Fano factors, bursts, and how
    neurons covary, where `ibl_v3` is as close as other real mice.
  * **Worse than `ibl_v2`:** the wheel-speed coefficient (0.35 against 0.12) and the stimulus coefficient (0.37 against
    0.20). Use `ibl_v2` when the size of single-neuron task responses matters.
  * By the rule fixed in advance 8 statistics are within the range between mice, 6 are close and 4 mismatch: wheel and
    stimulus coefficient, trough width and repolarisation ratio.
  * Random groups of nine real mice are farther from the rest than `ibl_v3` is in 9 % of draws. So it can still be told
    from real mice as a group.
  * Nothing was changed after this run, and these mice cannot serve as an untouched test again.
* **Validation mice** (`realism_v3.md`, 6 mice, looked at several times during the work): 0.217 for `ibl_v3`, 0.258
  for `ibl_v2`, 0.190 for other mice (interval of the difference -0.061 to -0.009). The final check is the fairer number.
* **Rates of `ibl_v3`.** Realised rates are within 2 % of their targets between 0.05 and 20 Hz (sum per band, seeds 21 to
  28, 200 neurons each, 300 s). Units below 0.05 Hz fire 12 % and units above 20 Hz 13 % too much.
* **Final check of `ibl_v2`** (`final_check.md`, 10 locked mice, opened once after everything was committed). The mean distance is
  0.259 for `ibl_v2` and 0.388 for `ibl_v1`; other real mice score 0.197. `ibl_v2` is closer in 14 of 18. By the rule fixed in
  advance, 11 are within the range between mice, 4 are close and 3 mismatch: ISI CV, the 100 ms Fano factor and the
  correlation of a unit with its own region are all too low. The median rate (2.7 against 3.7 Hz) got slightly worse than
  in `ibl_v1`. Nothing was changed after this run, and these mice cannot serve as an untouched test again.
* **Earlier table on validation mice** (`realism.md`, 6 mice). 0.232 for `ibl_v2`, 0.379 for `ibl_v1`, 0.222 for other mice.
  What to fix was chosen after looking at this table, so the final check is the fairer number.
* **Rates of `ibl_v2`.** Realised rates match their targets within 1 to 2 % per rate band over 300 s (seeds 21 to 25, 200 neurons
  each).
* **Dynamics** (`dynamics.md`, `shared_factors.json`). On validation insertions two shared latent factors predict
  held-out neurons better than the task alone in 6 of 6; region factors do not help. `ibl_v2` uses two shared factors. SLDS and LFADS were
  not evaluated, because the simpler model met the requirement.
* **Movement** (`kinematics.md`, `reach.md`, `reach_rows_ibl_v3.json`, `reach_rows_ibl_v2*.json`; seeds 1 to 10 without 9,
  whose recording has fewer than the 60 units the evaluation needs). R2 above the shift null:

  | | `ibl_v2` | `ibl_v2`, tuning off | `ibl_v3` | `ibl_v3`, tuning off |
  |---|---|---|---|---|
  | reach | 0.29 | 0.02 | 0.24 | 0.03 |
  | paw | 0.52 | 0.25 | 0.58 | 0.38 |

  What remains with tuning off comes from other task signals; for the paw that is most of it. The correlation between
  preparatory and movement tuning cannot be judged: the estimator gives similar values for shuffled directions.
* **Detection and localization of `ibl_v3`** (`acceptance_ibl_v3.md`; `ibl_v2` in `acceptance_ibl_v2.md`). F1 0.74 to 0.88 in
  7 of 8 sessions and 0.40 in one 32-channel session with few spikes and many false positives. The amplitude localizer has 10 to 15 um median
  axial error against 72 to 105 um for the spike-free null. Reporting the loudest site does as well or better in 7 of 8
  sessions (5 to 14 um). Baseline subtraction changes almost nothing here.
* **Stress** (`stress_ibl_v3.md`, 440 runs; also `stress_ibl_v2.md`, `stress_ibl_v1.md`). Signal to noise is what breaks
  detection: half the amplitude takes F1 from 0.77 to 0.58. Moving the drift RMS from the prior value to 60 um changes F1
  by -0.02 to +0.01 over 4 seeds.
* **Merging within 100 um does not help on real recordings** (`real_merge.md`). On 6 validation insertions F1 against the
  sorter changes from 0.565 to 0.559 (95 % interval of the difference -0.011 to +0.001) and duplicates rise from 10 to
  18 %. **`ibl_v3` predicts a gain of 0.07 at normal load, `ibl_v2` one of 0.03**, so the simulator is too kind to this
  change, and `ibl_v3` more so. Do not choose merge rules on it. The frozen detector stays as it is.

## Dashboard cost

At 384 channels, rendering plus detection takes about 4.3 s per simulated second (measured with `ibl_v1`) in one process with the machine to
itself, and longer with a browser rendering in software on the same cores (10 s took 60 to 120 s). At 32 channels 10 s
takes about 12 s in total. The brain, neurons, raster and metrics fill in as chunks finish. Sessions are limited to
60 s and three are kept. Traces are rendered on demand in 1 s blocks and never sent whole; the browser gets events and
binned data. Smoothness was only checked with software rendering, not on a GPU.

## Limits

* Positions perpendicular to the shank are assumed (half-normal, SD 30 um). A planar probe cannot measure them, and the
  3-D localization errors depend on this choice. Read axial error first.
* Footprint irregularity is a random gain field with the measured strength and grain. It is not cell morphology, and it
  is faded out between 120 and 200 um. Length constants come from sorter templates after spatial filtering, which makes footprints look steeper than raw.
* In `ibl_v3` a session is tied to one of 74 recorded probe paths. Its neurons are redrawn, its anatomy is not new.
* Resolved units follow the yield of the IBL sorter and its quality filter. Neurons that sorter misses are only
  represented by the unresolved background, whose density, amplitude and rate are placeholders.
* In `ibl_v3` shared activity depends on distance along the probe and not on the region, as in the data. In `ibl_v2` all
  regions share the same two factors.
* The time constants and loadings of the factors are matched to what an estimator returns, and several parameters trade
  off. They reproduce the statistics in the report. They are not measurements of a mechanism.
* The first seconds of a session change when its duration changes, because rates are normalised over the whole session.
* Switching on synaptic coupling raises mean rates above their targets. It is off by default.
* Drift is a slow random walk plus an optional ramp, with a depth gradient. There are no sudden jumps.
* The wheel and reach tasks are statistical sketches. The reach and paw tuning is assumed, with no counterpart in the
  mouse data, so decoding it says nothing about mice.
* NLB monkey data is a reference for kinematic decoding only and never enters the mouse priors.
* Synthetic localization error is accuracy against simulator truth. On real data without truth the same methods can only
  show consistency.
