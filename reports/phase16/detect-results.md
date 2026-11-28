# Phase 16 Part A: detector-v2.2, low-SNR recall at a fixed false-detection budget (software only)

No SystemVerilog, FPGA, fixed-point or earlier-phase file was changed. Sorter output is a comparison reference, not
ground truth. The primary measure is Phase 7's hybrid ground truth: real IBL windows with sorter-unit templates
injected at known times and amplitudes. Recall is chance-corrected against the untouched window.

Rule: `reports/phase16/detect_rule.json`, written before any run. Code: `scripts/phase16/` (`detectors16.py`,
`hybrid16.py`, `split16.py`, `sanity16.py`, `freeze_detector_v22.py`). Tests: `tests/test_phase16_detect.py`, which
is now in `scripts/run_regression.py` together with the Phase 7 hybrid tests.

## Why

detector-v2.1 still lost most low-amplitude spikes. On the Phase 7 locked set, chance-corrected recall was 0.20 at
3-4 sigma and 0.42 at 4-5 sigma. Phase 7 found that a 3-contact waveform classifier separated sorter-matched 3-4
sigma candidates at AUC 0.72-0.84, but it never built a detector from that finding.

## Data and split

The splits use fresh insertions. Each one needs at least 3 template units, because Phase 7's session E rested on a
single unit.

| Split | Sessions | Windows | Template units |
|---|---|---|---|
| Dev | A-D, J, K, L, N, O, P | 85 | 3-33 per session |
| Select | Q, R, U | 28 | 8 / 3 / 5 |
| Locked, single use | T, V, W, X1, X2, X3 | 72 | 15-34 |

Sessions I, M, S and X4 are excluded because they have fewer than 3 templates. None of the select or locked
sessions had ever been used to choose a detector; Phases 10-15 used them only as localization, identity and
decoding finals.

Each window gets 100 injections from 2.5 to 12 sigma. Matching uses 1 ms and 60 um.
- **Primary metric:** chance-corrected recall on the 3-5 sigma bins.
- **Operating point:** pooled false detections at most 1.20x v2.1 on the same windows.

## Candidates (dev, 34 configurations)

| Family | Best within the budget (dev) | Primary 3-5 sigma | FD vs v2.1 | Delta [95% CI] |
|---|---|---|---|---|
| v2.1 reference | - | 0.381 | 1.00 | - |
| Lower threshold only (control) | none within budget; 3.75 sigma gives 0.450 at x1.54 | - | - | - |
| ZCA spatial whitening | eps 0.1, 4 sigma | 0.311 | 1.04 | **-0.070** [-0.095, -0.046] |
| Matched filter, 24 taps + 0.5 x 2 neighbours | 3.5 sigma, no whitening | 0.510 | 1.12 | +0.129 [+0.094, +0.165] |
| Two-stage: 3 sigma candidates + logistic gate | no whitening, threshold 1.0 | 0.493 | 1.13 | +0.112 [+0.090, +0.136] |

- **Whitening hurts in this setup.** This holds at both eigenvalue floors and in combination with the matched filter
  and the two-stage gate (TS with whitening: 0.437 at x1.18). Median CAR already removes the common mode on these
  32-contact windows, and ZCA spreads each spike's footprint across contacts. Kilosort4 and MountainSort5 use
  whitening ahead of template matching, not ahead of a per-contact threshold.
- **The matched filter halves false detections at equal recall.** At 4 sigma: 0.360 at x0.53 vs v2.1 0.381 at x1.00.
- **Both learned families beat the lower-threshold control at every budget tested.** The two-stage gate at 0.5
  gives 0.555 at x1.38, against the control's 0.450 at x1.54.

## Selection (Q, R, U)

| Candidate | Delta [95% CI] | FD | Per session | Eligible |
|---|---|---|---|---|
| Matched filter | +0.067 [-0.009, +0.151] | x1.32 | Q +0.33, R +0.10, **U -0.11** | no |
| **Two-stage** | **+0.158 [+0.098, +0.221]** | **x1.19** | Q +0.32, R +0.26, U +0.01 | **yes** |
| Whitening | -0.006 [-0.046, +0.031] | x0.92 | - | no |

The matched filter lost recall on large spikes (5-7 sigma 0.78 vs 0.89). A single 0.8 ms kernel does not fit
every unit's width. The two-stage gate cannot lose a >= 4 sigma candidate by design.

## Locked run (T, V, W, X1-X3, 72 windows, single use): **passed**

| Measure | v2.1 | v2.2 | Delta |
|---|---|---|---|
| Hybrid recall 3-5 sigma (primary) | 0.294 | **0.410** | **+0.116 [+0.096, +0.135]**, every session positive (T +0.09, V +0.16, W +0.07, X1 +0.19, X2 +0.12, X3 +0.09) |
| Hybrid recall, all amplitudes | 0.653 | 0.706 | +0.053 |
| By bin 2.5-3 / 3-4 / 4-5 / 5-7 / 7-12 sigma | 0.05 / 0.16 / 0.42 / 0.66 / 0.86 | 0.10 / 0.27 / 0.55 / 0.73 / 0.88 | |
| False detections/s (hybrid, pessimistic) | 98.6 | 114.4 | x1.16 |
| Sorter channel-consistent F1 @ 0.2 / 0.5 / 1 / 2 ms | 0.395 / 0.420 / 0.450 / 0.505 | 0.417 / 0.444 / 0.474 / 0.527 | +0.022 to +0.024, every CI above 0, every session +0.018 to +0.027 |
| Sorter recall / precision @1 ms | 0.399 / 0.516 | 0.445 / 0.507 | |

Frozen as `reports/phase16/detector-v2.2.json`, with evidence hashes. It is v2.1 plus:
- 3-sigma candidates;
- candidates of 4 sigma and above kept unchanged;
- 3-4 sigma candidates kept only when the logistic score of their 3-contact snippet exceeds 1.0.

The classifier (`reports/phase16/ts_models.json`, `TS_w0`) was trained only on dev hybrid injections.

The 5-7 sigma bin also improved, even though candidates of 4 sigma and above are always kept. A spike whose detected
trough fell just below 4 sigma used to be lost; the gate now keeps it.

## Sanity check on real events (A4, `sanity_new_events.json`, descriptive)

On the untouched select and locked windows, the extra events v2.2 adds are correlated with the nearest sorter unit's
template:
- **New events:** median r 0.73; 91% have r >= 0.5.
- **Events shared with v2.1:** median r 0.68.
- **Random times on the same contacts:** median r 0.14; 8% have r >= 0.5.

So the new events are spike-shaped, not noise. This is partly circular, because the gate was trained to accept
template-like snippets. It shows that the additions are not threshold noise. It does not show that each one is a
real, distinct spike.

## Hardware cost (for the RTL port)

| Stage | Cost |
|---|---|
| Per sample | Unchanged from v2.1: same filter, CAR and noise path. The comparison threshold drops to 3 sigma. |
| Per 3-4 sigma candidate | 96 multiply-accumulates and one compare, on a 3 x 32-sample snippet buffer. On the locked set that is roughly 1,000-1,500 candidates/s per 32 contacts, so the gate is event-rate, not sample-rate. |
| Matched filter (not adopted) | 24 MAC per sample per contact |
| Whitening (not adopted) | 32 MAC per sample per contact |

The weights need fixed-point quantization and a bit-accurate reference before RTL. That is not done.

## Limits

- Hybrid templates come from well-isolated sorter units, so they lean toward clean units. False detections/s counts
  real spikes the sorter omitted, so absolute values are pessimistic. Compare configurations, not against zero.
- All insertions are visual-cortex IBL Neuropixels 1.0 recordings at 30 kHz.
- The classifier was trained on one set of dev labs. A shift in waveform shape could weaken the gate; Phase 7's
  session C had AUC 0.60. Every locked session improved, but this is not proven for other areas or probes.
- The matched-filter kernel was built from all dev templates, including the held-out dev session's own. It was not
  adopted, so the leak does not affect the result.
- Matched filter plus two-stage was not pre-registered, so it was not tested.
- v2.2 is float only. There is no fixed-point model or RTL for the gate or the NMS merge.
- The select and locked sessions are now used for detection. A further detector change needs new insertions.
