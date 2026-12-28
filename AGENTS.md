# Neurosig agent guidance

Reproducible path: MEArec → software reference → SystemVerilog detector → decoder inference → optional FPGA / later SKY130. Neuropixels is the inspiration; this repo does not implement a probe or analog front end. Default channel count is 32; keep it configurable.

## Frozen contracts

There are two detectors. Mixing them is the usual way to report a wrong number.

1. **MEArec / current RTL / C5G** — 32 kHz, no CAR, 300 Hz–6 kHz IIR, negative 6σ. Golden models: `scripts/filter_iir.py`, `scripts/detect_spikes.py`, `scripts/fixed_point_model.py`. RTL: `rtl/neurosig_pipeline.sv`. Do not change rounding or saturation without rechecking poles and the zero-input decay test (`scripts/stress_fixed_point.py`). Section outputs truncate toward zero.
2. **Real AP, software-only** — 30 kHz, `detector-v2.0` + integer `fixed-v1.1` (200–4500 Hz, median CAR, 4σ). Spec: `docs/phase6-rtl-contract.md`. Compare new arithmetic to `scripts/phase6/oracles.py`, not the model against itself. Bump the version, regenerate `tests/vectors/phase6/`, and rerun float-vs-fixed if the math changes. **No RTL implements this yet.**

Use `.venv/bin/python` after `bash scripts/setup.sh`. Locks in `requirements*.txt` are the package source of truth. Keep venvs, MEArec outputs, IBL caches, and FPGA build products out of Git.

## Do not

- Edit `rtl/` or golden-model arithmetic to support `viz/`. Viewer code stays under `viz/`. Neuropixels playback is sorted spikes, not ADC samples.
- Fold localization into `scripts/` DSP. It lives in `edge/`. `viz/sim/localization.py` is a display adapter. No localization RTL until a bit-accurate Python model and packet freeze exist (`docs/rtl-acceleration-localization.md`).
- Compare IBL sorter times to raw samples without `scripts/phase5/data.py` (session clock → probe samples). Quote channel-consistent F1 plus the shifted-reference chance level, not unconstrained recall alone.
- Use ground-truth xyz as decoder features. Occupancy bins must use the recording’s y range, not the synthetic 0–620 µm default.
- Treat missing IBL windows as passes; `scripts/run_regression.py` reports `missing_dataset`.
- Claim C5G IBL playback as the CAR/4σ detector. That board path is the no-CAR 32 kHz adaptation.
- Report area, power, or clock as measured unless the tool actually ran. The 100 MHz figure on the generic pipeline is an assumption; C5G is a 50 MHz fit of a different schedule.

## Brain Factory (`simfactory/`, `docs/brain-factory.md`, `reports/simfactory/`)

Seeded generator of synthetic mouse Neuropixels sessions with exact ground truth, plus the `/factory` dashboard.

- `placeholder` priors are never calibrated values. `ibl_v1`, `ibl_v2` (both frozen) and `ibl_v3` (default, frozen) are fitted on calibration mice only; do not tune on the validation split (`reports/simfactory/split_manifest.json`).
- The locked split was used once, on `ibl_v2` digest `b29afa664fea9ec8` (`reports/simfactory/final_check.json`, 10 insertions). Do not run it again or tune on it; a new claim needs new mice.
- `ibl_v3` (digest `840e08c472e116e8`, 74 calibration mice, `calibrate/refine_v3.py`) was tested once on nine unopened validation mice (`reports/simfactory/final_check_v3.json`): 0.183 against 0.200 for `ibl_v2`, difference not established; covariance and spike timing better, wheel and stimulus coefficients worse. Those mice are used up too.
- Do not change how sessions of any existing priors are generated: `test_footprint.py`, `test_motor.py` and `test_frozen_priors.py` hold their checksums.
- `calibrate/real_merge.py` has no `--help`; any call without `--prepare` runs the whole evaluation.
- Synthetic scores are accuracy against simulator truth. Report the spike-free null and the peak-channel baseline next to any localization error.
- Randomness goes through named streams in `seeds.py`; adding a draw to an existing stream changes every session after it.
- Monkey NLB data is a kinematics reference only and must not enter the mouse priors.

## Tests

```sh
.venv/bin/python scripts/run_regression.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s edge/tests
```

Formal: `bash formal/run_formal.sh`. FPGA: `fpga/README.md`. Current vs superseded reports: `reports/README.md`.


## Completed phases 8–15 (software only)

- Phase 8 (software only, `edge/phase8/`, `docs/phase8-localization.md`, `reports/phase8/`): reproduced the v3 324-event baseline, added the K=1 fast tier and a calibrated K≤2 space-time pipeline with an overlap benchmark and 13 registered experiments; synthetic final pool 5.0/29.6/40.4 µm (accepted 93.8%, region coverage 91.2%), real-data stability and visual-decoding gains **not** achieved (see `reports/phase8/phase8-validation.md`). Final pools are single-use. No RTL, FPGA, detector, or `edge/localize/*` change.
- Phase 9 (software only, `edge/phase9/`, `reports/phase9/`): corrected probe-clock localization baseline reproduced, null-controlled stability harness (raw-path stability is an offset artifact), frozen P9 configuration (hash `5ed8a69b97eb`), nuisance-common-mode two-source fit, decoding revisit (null). Locked sessions E-H were used once for P9. Spread target (-25%) and decode target (+3 pts) missed; see `reports/phase9/phase9-validation.md`. No RTL, FPGA, detector or `edge/localize/*` change.
- Phase 10 (software only, `edge/phase10/`, `reports/phase10/`): gap-closing for the localization brief (segments, SNR dependence, peak-electrode removal, triples, dt sweep, dropout during overlap, memory) and a fresh locked set I-L (`reports/phase10/split_manifest_phase10.json`, used once for P9/P10). P10 (hash `8a56becbfc85`) = P9 + dead-contact exclusion. Spread (-25%), false-two (<=5%) and decode (+3 pts) targets missed; see `reports/phase10/phase10-validation.md`. No RTL, FPGA, detector or `edge/localize/*` change.
- Phase 11 (software only, branch `phase11-localization`, `edge/phase11/`, `reports/phase11/`): detector- vs sorter-referenced localization (median unchanged, tail -9 to -12%), forward-model study with MEArec biophysical check (no model retained), difficult-session taxonomy (reference/isolation quality), dead-contact fallback, OV-A count rule, Mondrian calibration, runtime gating (failed). Frozen P11 hash `188c8efd636e`; final set M-P (`reports/phase11/split_manifest_phase11.json`) used once. Spread, false-two, simultaneous-pair, triple and <=2 ms targets missed; see `reports/phase11/phase11-validation.md`.
- Phase 12 (software only, branch `phase12-localization`, `edge/phase12/`, `reports/phase12/`): unit-level pooling (-61% at N=5, -90% at N=50 on final Q-S; early/late drift 2-7x), spatiotemporal single-event variants (targets missed; weighted_scan biased 45-58 um on MEArec sources, replaced by mean3+line20), expanded overlap benchmark with biophysical singles (P11 phantom two-source 67-85%; P12-LR false two 2.2% at low recall), complete-population uncertainty, runtime (0.9 ms single source; >= 2 cores for the full pipeline). Frozen P12 hash `5f07b9153c22`; final set Q-S (`reports/phase12/split_manifest_phase12.json`, only 3 eligible insertions) used once. See `reports/phase12/phase12-validation.md`.
- Phase 13 (software only, `edge/phase13/`, `scripts/phase13/`, `reports/phase13/`): visual decoding on IBL A-S and Allen Visual Coding Neuropixels (DANDI 000021, 5 mice, streamed). Timing helps (+3-5 pts contrast / SG orientation / SF); spatial maps do not beat counts, permuted positions or cross-mouse baselines; simulation gives the precision-vs-code-scale rule. The Allen `dmap_p12` result is invalid (waveform channel-mapping defect). Optional environments: `data/ibl-venv` (analysis, scikit-learn) and `data/allen-venv` (pynwb, remfile, dandi).
- Phase 14 (software only, branch `phase14-source-identity`, `edge/phase14/`, `scripts/phase14/`, `reports/phase14/`, `docs/phase14-localization.md`): morphology-disjoint biophysical count benchmark (7 never-simulated cell models in the final, NP1 + NP2), spatially whitened extended-neuron null `ms3` with label-free per-recording threshold self-calibration, sorter-free online association (OU-P14), drift tracking (Kalman), conformal uncertainty, fast exact K<=3 path, corrected Allen waveform map (`edge/phase14/allen_map.py`). Frozen P14 hash `9d8006e97d8f`; final sets (unseen morphologies, IBL T-W `reports/phase14/split_manifest_phase14.json`, 6 new Allen mice `reports/phase14/allen_split14.json`) used once. Pair-recall and pair-error targets missed; the measured identifiability limit is in `reports/phase14/phase14-validation.md`. The count rule is a single-event rule: pooled high-SNR real templates exceed the null.
- Phase 15 (software only, branch `phase15-research`, `edge/phase15/`, `scripts/phase15/`, `reports/phase15/`, `docs/phase15-research.md`): dashboard (`dashboard_phase15.json`), registry, frozen P15 hash `1bcba1777bd6`. Final IBL X1-X4 (`reports/phase15/split_manifest_phase15.json`; X4 unusable for identity and decoding) and 6 new Allen mice (`reports/phase15/allen_split15.json`), used once. D-P15 area x functional-cluster decoder: cross-animal spatial frequency 0.536 vs 0.438 (6/6 mice), other tasks unchanged. ID-P15 (`tau_rel` 0.2): HQ coverage +16-23 pts. B-P15 learned count model, A-P15 ms3+line20 average and LOMO conformal discs are cross-validated only, because no unused morphology remains. Batched runtime path: 1.04-1.08 ms per event, 2-worker capacity 1,900-2,200 events/s. Most stretch targets were missed; see `reports/phase15/phase15-validation.md`.

Notes for later work:

- Phase 15 (`edge/phase15/`, `scripts/phase15/`, `reports/phase15/`): the Allen and IBL final sets are exhausted (used once). No unused BBP morphology remains, so new biophysical claims are leave-one-morphology-out unless new cell models are generated. Cross-animal decoding runs in `data/ibl-venv` (`scripts/phase15/batch_xa.sh`); Allen downloads go through `scripts/phase15/fetch_watchdog.sh` (stalled DANDI streams hang without it). B-P15 is a research configuration; the deployment count model is still frozen P14.

## Open

- Implement `fixed-v1.1` in RTL against the Phase 6 vectors.
- SKY130 / OpenROAD after that match.
- Visualization markers for truth vs estimate vs electrodes must stay distinct. CCF is not a human neuron coordinate.

If you explain a conversion or threshold, let the user compute the quantization before pasting a finished implementation. Record seeds, widths, and the command that produced a claimed number.
