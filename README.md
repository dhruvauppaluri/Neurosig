# Neurosig

**New here? Start with the [showcase](SHOWCASE.md)**: a guided tour of the results, with charts and a source link for every number.

Hardware-oriented spike detection for Neuropixels-style recordings: simulate a short MEArec stream, keep a bit-accurate software reference, implement the filter and detector in SystemVerilog, and check it in simulation and on a Cyclone V board. Localization, packet emulation, and a 3D viewer sit beside that path; they are not on-chip.

There are two detector contracts. Do not mix them.

| | MEArec / current RTL / C5G | Real AP (Python, frozen for later RTL) |
| --- | --- | --- |
| Rate | 32 kHz | 30 kHz native |
| Front end | per-channel 300 Hz–6 kHz IIR, no CAR | 200–4500 Hz IIR, then median CAR |
| Threshold | negative 6σ MAD | 4σ, offline registers |
| Status | Verilator + C5G match Python on the seeded 1 s recording | `fixed-v1.1` / `detector-v2.0` specified and vectorized; **no RTL yet** |

Sorter output is an agreement reference, not biological ground truth. SKY130 / OpenROAD work has not started.

## Layout

| Path | Role |
| --- | --- |
| `scripts/` | MEArec smoke, ADC, float/fixed DSP, regression |
| `rtl/` | SystemVerilog filter, detector, merge, count decoder |
| `fpga/` | Cyclone V GX (C5G) JTAG playback |
| `formal/` | SVA k-induction for the decoder and biquad controller |
| `edge/` | localization, NSG1 software link, IBL pilots |
| `viz/` | research UI (sorted-spike playback, not ADC) |
| `docs/` | frozen contracts and interface notes |
| `reports/` | measured results; see [reports/README.md](reports/README.md) |
| `tests/` | unit tests and Phase 6 RTL vectors |

## Setup

Needs network, Python 3, a C/C++ compiler, and `make`.

```sh
bash scripts/setup.sh
.venv/bin/python scripts/smoke_mearec.py
.venv/bin/python scripts/run_regression.py
```

`setup.sh` installs a project-local `uv` under `.tools/` and the env under `.venv/`. Locks live in `requirements-lock.txt`. Generated recordings, caches, and venvs stay out of Git.

The smoke test (seed 42) writes `data/smoke/`: two templates, 32,000 samples × 32 channels at 32 kHz, nine ground-truth spikes. [MEArec](https://mearec.readthedocs.io/en/latest/installation.html).

## Software reference (MEArec path)

```sh
.venv/bin/python scripts/unfiltered_mearec.py   # optional: inspect range before ADC
.venv/bin/python scripts/quantize_adc.py        # signed 16-bit, ±135 µV
.venv/bin/python scripts/filter_iir.py          # 300 Hz HP + 6 kHz LP biquads
.venv/bin/python scripts/detect_spikes.py       # 6σ, 1 ms refractory, 0.5 ms merge
.venv/bin/python scripts/fixed_point_model.py   # Q2.30 coeffs, 24-bit states
.venv/bin/python scripts/stress_fixed_point.py --trials 100
```

ADC: one LSB = `270/65536` µV; round half away from zero, then saturate. Filter sections truncate toward zero (nearest rounding left a 127-code zero-input limit cycle). Thresholds are offline MAD, not on-chip. Numbers for the seeded recording and the 100-trial stress suite are in `reports/setup-validation.json`, `data/detections/summary.json`, and `reports/fixed-point-stress.json`.

## RTL and formal

The pipeline is `sample_input` → two biquads → per-channel detector → 16-sample merge (`rtl/neurosig_pipeline.sv`). Directed testbenches live next to each module under `rtl/tb/`. Full-recording check:

```sh
.venv/bin/python rtl/tb/generate_pipeline_reference.py
verilator --binary --timing -j 4 -Wno-fatal --top-module neurosig_pipeline_reference_tb \
  --Mdir /tmp/neurosig-verilator-pipeline \
  rtl/tb/neurosig_pipeline_reference_tb.sv rtl/neurosig_pipeline.sv rtl/sample_input.sv \
  rtl/spike_band_filter.sv rtl/biquad_controller.sv rtl/biquad_controller_pipelined.sv \
  rtl/biquad_state.sv rtl/biquad_arithmetic.sv rtl/spike_detector_multichannel.sv \
  rtl/spike_detector_channel.sv rtl/spike_event_merge.sv rtl/spike_event_merge_serial.sv
/tmp/neurosig-verilator-pipeline/Vneurosig_pipeline_reference_tb \
  +ADC=data/quantized/adc_codes.hex +THRESHOLDS=/tmp/neurosig-thresholds.txt \
  +EVENTS=/tmp/neurosig-merged-events.txt +OBSERVED=/tmp/neurosig-rtl-events.txt
.venv/bin/python rtl/tb/evaluate_pipeline_events.py
```

That run matches all nine Python events on the seeded recording (`reports/rtl-pipeline-validation.json`). Throughput and dense-stream stress: `reports/rtl-throughput.json`, `reports/rtl-stress.json`. Assert `flush` only after the filter drains; reset between recordings.

Count decoder: `scripts/synthetic_decoder.py` and `scripts/neuropixels_decoder.py` train Q8.8 linear models; `rtl/spike_count_decoder.sv` matches those scores. The Neuropixels file is sorted trial counts, not raw voltage.

SVA proofs for the decoder score and the biquad handshake: [`formal/README.md`](formal/README.md). The controller proof black-boxes arithmetic.

## FPGA

[`fpga/README.md`](fpga/README.md) — Terasic C5G, 50 MHz, JTAG mailbox. Seeded 1,024,000-sample playback matched the nine Python/Verilator events. Host transfer is far below real time. A public 1 s IBL window, resampled 30→32 kHz, matched the **no-CAR** Python event; that is not the frozen CAR detector. Record: [`reports/c5g-fpga-validation.md`](reports/c5g-fpga-validation.md).

## Real recordings (Python)

IBL AP is 30 kHz. Sorter times must be mapped onto the probe clock (`scripts/phase5/data.py`). Chance-adjusted, channel-consistent F1 is the metric to quote; unconstrained 1 ms recall is inflated.

- Frozen software model: `detector-v2.0` + `fixed-v1.1` (median CAR). Contract: [`docs/phase6-rtl-contract.md`](docs/phase6-rtl-contract.md). Vectors: `tests/vectors/phase6/`.
- Engineering summary: [`reports/phase6/phase6-validation.md`](reports/phase6/phase6-validation.md).
- Older Phase 3–4 IBL numbers used the wrong clock; originals kept, conclusions listed in [`reports/DEPRECATIONS.md`](reports/DEPRECATIONS.md).

Optional IBL env: `./scripts/setup_ibl.sh` then `data/ibl-venv/bin/python …`. Cache stays under `data/neuropixels/`.

## Edge and viewer

`edge/` localizes snippets (amplitude, template, quasi-static scan). `robust_scan` refuses a point if the trough footprint is bimodal. Template matching is the default recommendation on the synthetic set. Localization RTL is not implemented.

`viz/` is a separate UI: stylized anatomy, toy synthetic activity, and mouse sorted-spike playback on the visual region. Setup: [`viz/README.md`](viz/README.md).


## Phase history (8–15, software only)

Each phase's full results, splits and missed targets are in its validation report under `reports/phaseN/`. Superseded conclusions are listed in [`reports/DEPRECATIONS.md`](reports/DEPRECATIONS.md).

### Phase 8: localization optimization (software only)

New `edge/phase8/` code adds a temporal-rank-1 K=1 fit (`RefinedScanLocalizer`, ~1.3 ms), a K≤2 space-time fit with a shared-waveform overlap test, conformal 90% regions with accept/reject, an overlap benchmark, and a registry of 13 experiments. On the single-shot synthetic final pool (n=450, half contaminated by a second source) the full pipeline accepted 93.8% with 5.0/29.6/40.4 µm median/p90/p95 and 91.2% region coverage, against 18.0/44.7/53.6 µm for beamform and 18.3/41.0/49.2 µm for template (no rejection). Resolvable-pair recall was 89.2% with a 5.0% false two-source rate (targets 90%/5%: narrowly missed), and the difficult-pair p90 gain did not replicate on the final pool. **On real IBL recordings the Phase 8 fit was less stable than beamform** (within-unit spread 26.0 vs 19.3 µm on locked sessions E–H), and better localization **did not improve** left/right visual decoding over eight insertions (−0.22 pt, CI −0.43…+0.02). The full pipeline is ~14× the robust-scan runtime; the fast tier is 1.6×. Under forward-model mismatch coverage dropped to 77.8%. See `reports/phase8/phase8-validation.md` and `docs/phase8-localization.md`. No RTL, FPGA, or detector change.

### Phase 9: corrected real-data localization (software only)

The corrected probe-clock baseline reproduces the Phase 6 pilot (21.7 / 20.0 / 19.4 / 22.6 µm) and, with a null control, shows that raw-snippet "stability" was a static channel-offset artifact. A frozen configuration (baseline subtraction, snippet CAR, dead-channel interpolation, a forward model calibrated to the measured real footprint, noise-aware robust-scan rejection) lowers axial disagreement 18-30% and within-unit spread 7-19% on locked sessions E-H (best-vs-best -9.5%, short of the -25% target), cuts unknown-dropout instability 29-82%, and raises `robust_scan` validity from 68% to 99%. A common-mode-nuisance two-source fit reaches 94.5% resolvable-pair recall with 3.2% false two-source declarations on a real-like synthetic pool, but large errors are not reduced. Better localization still does **not** help visual decoding (-0.33 points over 8 insertions; position features are almost fully explained by counts). The same configuration is much worse on the old broad-footprint synthetic data. See `reports/phase9/phase9-validation.md`. No RTL, FPGA or detector change.

### Phase 10: localization gaps and a fresh locked set (software only)

Phase 10 runs only what Phases 8-9 left out, then evaluates once on four never-used insertions I-L from four labs (24 windows, 1,437 sorter events). Within-unit spread is flat across early/middle/late recording segments; it is dominated by low-SNR sorter events (deviation falls 4x (dev) to 12x (locked) from the lowest to the highest SNR quintile). On I-L the frozen P9 configuration lowers spread only 4-8% (robust scan 18%, with validity 78% to 99%), so the -25% target is again missed, and 2 of 4 sessions get slightly worse. Interpolating unknown dead contacts was found to create phantom second sources (52-87% false two-source rate under dropout); excluding them instead (P10, hash `8a56becbfc85`) brings that to 6-10% and lowers the median dropout shift, but worsens its p90 on the locked set. A greedy third-source extension recovers all three sources in 20% of triples (opt-in). The false two-source rate on fresh pools is 7.5-8.3%, not Phase 9's 3.2%. Localization still adds nothing to visual decoding on the four new insertions (-0.4 to +0.2 points). See `reports/phase10/phase10-validation.md`. No RTL, FPGA or detector change.

### Phase 11: real-neuron localization reliability (software only)

Phase 11 compared sorter-referenced, detector-referenced and locally aligned events on identical real recordings, then tested forward models, difficult sessions, dead-contact tails, source-count rules, conditional calibration and runtime. It ended with a single evaluation on four new insertions M-P. The dominant limit on real data is signal quality and reference reliability, not the spatial model. Only 39% of final sorter events show a measurable trough, IBL-"good" units localize at 4-11 um in every session, and detector referencing or alignment trims the p90 tail by 9-12% but does not lower the median (final matched spread 12.1 vs 12.7 um). Flexible forward models predict held-out contacts better yet localize less consistently, so the lambda=20 line source stays. The frozen P11 (hash `188c8efd636e`) adds a dead-contact fallback that halves the dropout median shift against P9 and cuts the p90 15% against P10 at 94% coverage. It also adds an axial-only boundary rule (resolvable-pair recall 92.6%, but 9.2% false two-source declarations on the final pool) and Mondrian calibration (90.5% coverage, about 90% per SNR group, regions 76% smaller). Single-source localization runs at <1 ms per event; the K<=2 overlap fit (about 9 ms) is not sustainable for every event. See `reports/phase11/phase11-validation.md`. No RTL, FPGA or detector change.

### Phase 12: unit-level localization, source counting and runtime (software only)

Phase 12 separates unit-level from event-level localization and evaluates once on fresh sessions Q-S plus a fresh-template biophysical pool. Pooling disjoint spikes of a sorter unit (Huber-robust mean waveform, line20) cuts within-unit disagreement by 61% at 5 spikes and 90% at 50 spikes on the final sessions. Pools taken early and late in a session still disagree 2-7 times more than random pools, so drift is reported. Sorter-free online grouping is not yet reliable (one final session at 26% purity). Spatiotemporal single-event variants miss the stability targets on the final sessions, and stability and accuracy disagree: the former headline engine is biased by 45-58 um on MEArec/NEURON sources, so P12 uses mean3 + line20. The key negative result: a line-source K<=2 fit declares phantom second sources for 67-85% of realistic single neurons and real events, so earlier 3-9% false-two figures were benchmark artifacts. P12-LR holds false two at 2.2% [1.7, 2.9] at the cost of pair recall (50%; 14% for biophysical pairs). Complete-population uncertainty coverage is 82% under the Phase 11 protocol; identifiability-scaled single-event regions reach 90.9% proxy coverage at one third of the area of a fixed disc. Single-source localization takes 0.9 ms; the full pipeline needs two cores for the measured event rate. Frozen P12 hash `5f07b9153c22`. See `reports/phase12/phase12-validation.md` and `docs/phase12-localization.md`. No RTL, FPGA or detector change.

### Phase 13: visual information in spatial and temporal activity (software only)

Phase 13 decodes visual stimuli from public IBL (18 insertions) and Allen Brain Observatory Neuropixels (5 mice) recordings with fixed, blocked-CV protocols, matched-capacity and shuffled controls, and single-use final splits. The Steinmetz baseline reproduces exactly (90.4%). Stimulus side, contrast level, grating orientation (median error about 3-5 deg), spatial frequency and 118-way natural-image identity decode well above controls; stimulus presence does not, in the 40-120 ms IBL window. Precise timing adds 3-5 points for contrast, static-grating orientation and spatial frequency across independent sessions. Spatial maps from unit or per-spike positions never beat spike counts. They beat permuted positions only inconsistently, and they do not generalize across mice. Position noise up to ~25 um does not change decoding, and a controlled simulation shows localization matters only when the code is spatially organized at a scale larger than the position error. See `reports/phase13/phase13-validation.md` and `docs/phase13-visual-decoding.md`.

### Phase 14: neural source identity, online units, drift and visual decoding (software only)

Phase 14 separates one complex neuron from two overlapping neurons on a morphology-disjoint MEArec/NEURON benchmark. The final set uses 7 cell models never simulated before, on Neuropixels 1.0 and 2.0 geometry, with background noise from 4 fresh IBL insertions.

- **Overlap.** The phantom second source is mostly real correlated background. Spatial whitening plus a 3-component "extended neuron" null (P14, threshold self-calibrated per recording without labels) keeps false additional neurons at 1.3-3.2%. It recovers 33-51% of resolvable pairs, about 2x P12-LR at matched false-positive rates (AUC 0.90 vs 0.75-0.79), and 8-15% of triples.
- **Identifiability limit.** A noise-free experiment shows the 32-contact limit: one neuron's own complexity caps recall near 56% even without noise.
- **Online units.** Sorter-free online association reaches 96.7% precision with 59.5% coverage on high-quality events from the fresh sessions, and pooled unit positions are 61% less variable than single events.
- **Drift.** A Kalman tracker cuts drift-tracking error 2.4-4x in ground-truth simulations.
- **Runtime.** The fast count path takes about 2 ms per event, and 2 worker processes sustain 1.7x the busiest measured event rate.
- **Visual decoding.** The Allen waveform-map defect is fixed. On 6 new mice and 4 new IBL insertions, 50 ms timing adds 3-5 points for grating orientation, spatial frequency, Gabor position and IBL contrast. Localization still adds nothing beyond activity. Per-area population features decode spatial frequency, orientation, Gabor position and natural-image identity above chance in every held-out mouse (spatial frequency 0.42 vs 0.20 chance).

See [`reports/phase14/phase14-validation.md`](reports/phase14/phase14-validation.md) and [`docs/phase14-localization.md`](docs/phase14-localization.md).

### Phase 15: multi-track research cycle (software only)

Phase 15 pushes every Phase 14 track from the frozen P14 baseline, with a dashboard, an experiment registry and a single-use final on 4 new IBL insertions and 6 never-opened Allen mice (frozen P15 hash `1bcba1777bd6`). All 13 biophysical morphologies were already used, so overlap, localization and uncertainty results are leave-one-morphology-out cross-validation, not final results.

- **Cross-animal decoding.** Grouping units by CCF area and by a label-free functional cluster of their averaged response raises spatial-frequency accuracy on the new mice from 0.438 (Phase 14 spec, same mice) to 0.536 (6/6 mice improved; target 0.60). Orientation, Gabor position and natural-image identity stay within about 1 point of the reference.
- **Online identity.** An amplitude-proportional assignment threshold raises high-quality coverage from 0.51 to 0.74 (2 s windows) and from 0.69 to 0.85 (30 s windows), with high-quality precision 1.00 and 0.97. All-event coverage stays near 10%.
- **Overlap (cross-validated).** A learned count model raises resolvable-pair recall from 31% to 42% and triple detection from 32% to 56% at a pooled 1.4% false additional-source rate. The worst morphology reaches 8.9%.
- **Localization (cross-validated).** Averaging the ms3 and line20 centres cuts the median error from 21.8 to 15.7 um. Conformal discs cover 0.90 overall, but only 0.76-0.85 for pairs, triples and low-SNR events.
- **Runtime.** A batched path processes real events in 1.04-1.08 ms each (0.8 ms in batches). Two workers sustain 1,900-2,200 events/s with no drops (Phase 14: 773).
- **Not replicated.** On the new IBL insertions the Phase 13 timing advantage did not replicate; decoding is near chance there.

See [`reports/phase15/phase15-validation.md`](reports/phase15/phase15-validation.md) and [`docs/phase15-research.md`](docs/phase15-research.md).

## Next

1. Implement `fixed-v1.1` in SystemVerilog against the Phase 6 vectors.
2. Decide whether 200–4500 Hz stays the shipped band (one of four locked IBL sessions got worse).
3. SKY130 / OpenROAD only after that RTL matches the vectors.

When changing arithmetic, record seed, widths, rounding, and a command that reproduces the number. Agent rules: [`AGENTS.md`](AGENTS.md).
