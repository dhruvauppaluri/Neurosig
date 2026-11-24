# Phase 7: hybrid ground truth and detector-v2.1 (software only)

No SystemVerilog, FPGA, fixed-point or earlier-phase file was modified. Sorter output remains a comparison
reference. The new primary measure is *hybrid* ground truth: real IBL windows with injected spikes at known times.

## Why

Detector recall against the sorter stayed near 0.45-0.50 across every Phase 5 variant, and the sorter omits small and
multi-unit spikes, so it could not say how many real spikes the detector loses or where.

## Diagnosis (v2, `scripts/phase7/headroom_diag.py`, `scripts/phase7/big_miss.py`)

* Of sorter spikes with a trough >= 5 sigma, 5-15 % (26 % in session F) were seen on the sorter's contact and then
  dropped by the global 0.5 ms merge, which keeps one event on the whole probe. Phase 5's "merge/veto 0.8 %" used
  unconstrained matching, which credits any event within 1 ms anywhere.
* For 3-4 sigma candidates, a waveform classifier or 3-contact matched filter separates sorter-matched spikes from the
  rest at AUC 0.72-0.84 in sessions A, B and D, but transfers poorly to C (0.60-0.62). Not yet pursued.
* Session F (locked, descriptive only) has the weakest spikes (median 3.6 sigma, 28 % below 3 sigma) and the largest
  merge and timing losses. Its cause is not established.

## Hybrid ground truth (`scripts/phase7/hybrid.py`, `tests/test_phase7_hybrid.py`)

Templates: per insertion, the per-sample median over isolated sorter spikes (>= 60, re-aligned to the trough, rank-3
SVD). Injection at native contacts, amplitude set as the trough of the filtered template in units of the contact's
noise sigma. Truth contact = largest sigma-normalised trough (the merge criterion). Recall is chance-corrected with a
control: the same scoring on the untouched window, (recall - control) / (1 - control).

v2 on A-D (2,640 spikes, `hybrid_v2.json`): chance-corrected recall 0.68 (3-4 sigma 0.20, 4-5 0.42, 5-7 0.68,
7-12 0.88); 0.70 for isolated spikes vs 0.60 when a sorter spike lies within 0.5 ms; no gap without the merge.

## Merge selection and confirmation (`scripts/phase7/confirm_merge.py`)

Rule written first: `merge_selection_rule.json`. Selection (calibration + selection, A-C, seed 11) chose
`nms 100 um` (+0.034 [+0.024, +0.044], false detections x1.28). Held-out confirmation (A-D, fresh seed 23, single use):
+0.048 [+0.036, +0.061], x1.17, every session positive; sorter F1 @1 ms 0.553 -> 0.566. The held-out windows had
appeared as background in the earlier pooled descriptive run; disclosed in the rule.

## detector-v2.1 and the locked evaluation (`scripts/phase7/run_locked_v21.py`)

`detector-v2.1.json` = v2 with strongest-first suppression within 0.5 ms and 100 um (`merge="nms"`,
`merge_radius_um=100`). Frozen with evidence hashes before the locked run. Rule: `locked_rule_v21.json`.
Phase 6 locked_final E-H, 24 windows, single use (`locked_v21.json`). **Passed.**

| Measure (v2 -> v2.1) | Result |
|---|---|
| Hybrid chance-corrected recall (primary) | 0.700 -> 0.725, +0.025 [+0.016, +0.036], FD x1.21; E +0.056, F +0.024, G +0.015, H +0.006 |
| Sorter channel-consistent F1 @1 ms (chance 0.18) | 0.498 -> 0.515, +0.017 [+0.011, +0.023]; recall 0.448 -> 0.491, precision 0.560 -> 0.542 |
| @0.5 / 2 ms | +0.015 / +0.019, both CIs above 0 |
| Per session dF1 @1 ms | E +0.031, F +0.013, G +0.010, H +0.008 |

The v2 locked F1 (0.498) reproduces the Phase 6 report.

## Limits

* Hybrid templates come from well-isolated sorter units, so they lean toward clean units. Locked session E produced
  only one template from its cached windows, so E's hybrid delta rests on one unit.
* False detections/s count spikes the sorter omitted, so absolute values are pessimistic. Compare configurations,
  not against zero.
* Four development and four locked insertions, all visual cortex.
* v2.1 is float only. No fixed-point model or RTL implements the NMS merge. In hardware it replaces "keep the strongest
  across the probe" with strongest-first suppression plus a contact-distance check, which changes
  `rtl/spike_event_merge.sv` and the fixed-point reference.
* The locked set has now been used for v2.1. A further detector change needs new locked windows.
