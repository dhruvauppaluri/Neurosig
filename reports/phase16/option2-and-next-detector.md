# Phase 16 follow-up: threshold-crossing decoding (option 2) and how to strengthen detector-v2.2

Software only. The decoding study is semi-synthetic, as stated in its rule (`reports/phase16/detdecode_rule.json`,
written before any run). The detector studies use dev sessions only. The select and locked sessions are untouched.

## 1. Does decoding from threshold-crossing counts beat sorted units?

**Method** (`scripts/phase16/detdecode16.py`; results in `reports/phase16/detdecode/`):
- **Data:** real Allen sorted units from 8 mice, in 5 x 50 ms bins over 0-250 ms after stimulus onset.
- **Detector loss:** each spike is kept with the probability the detector achieved for that amplitude in the locked
  hybrid run, applied separately for v2.1 and v2.2. Unit amplitude is the trough of the v2-filtered mean waveform
  divided by a noise sigma of 7.3 uV.
- **False events:** added per channel at the measured false-detection rate.
- **Threshold-crossing counts:** units pooled by peak channel.
- **Decoder:** the Phase 13 blocked-CV logistic regression.

Balanced accuracy, mean of 8 mice:

| Task (chance) | Sorted, every spike | Sorted + v2.2 loss | Channel counts, every spike | Channels + v2.2 loss + false events | Channels + v2.2 loss, no false events |
|---|---|---|---|---|---|
| DG orientation (0.125) | 0.696 | 0.665 | 0.657 | 0.590 | 0.641 |
| SG spatial frequency (0.20) | 0.884 | 0.867 | 0.858 | 0.789 | 0.834 |
| Natural images (0.008) | 0.732 | 0.696 | 0.680 | 0.540 | 0.627 |

- **Option 2 was not better here.** Sorted units beat channel counts in every condition:
  - perfect detection: +0.026 to +0.053 (7-8 of 8 mice);
  - with v2.2 loss and false events: +0.074 to +0.157 (8 of 8);
  - with v2.2 loss and no false events: +0.023 to +0.067.
- **Most of the gap is false events, not lost spikes.** Removing them recovers most of the channel-count loss.
- **v2.2 versus v2.1 matters little for decoding** in this setup:

  | Task | v2.2 − v2.1, sorted units | v2.2 − v2.1, channel counts |
  |---|---|---|
  | DG orientation | −0.002 | −0.001 |
  | SG spatial frequency | +0.007 | +0.002 |
  | Natural images | +0.013 (8 of 8 mice) | +0.010 |

  The gain grows when noise is higher: at sigma 10 uV, natural images gain +0.024 (sorted) and +0.026 (channels).
  The reason is that Allen's "good" units are already large (median about 8 sigma), so they sit where v2.1 and v2.2
  barely differ.
- **The run-to-run noise floor is about 0.003.** The fd0 rerun drew different random numbers and moved the
  identical sorted + v2.1 representation by that much.

**Why this does not settle option 2:**
- The simulation is biased against threshold crossings. Real crossings also capture unsorted multi-unit spikes, which
  carry stimulus information. Here every false event is pure noise. Our false-detection rate counts real spikes the
  sorter omitted, so it is pessimistic.
- The literature is mixed:
  - Macaque BCI studies found thresholding at -3 to -4.5 x RMS within about 5% of sorting, and more stable across
    days ([Christie et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4332592); [2019](https://pubmed.ncbi.nlm.nih.gov/30822756)).
  - Others favour sorting ([PMC4454741](https://pmc.ncbi.nlm.nih.gov/articles/PMC4454741)).
  - Spike-amplitude features without clustering beat both in one study
    ([PMC5513987](https://pmc.ncbi.nlm.nih.gov/articles/PMC5513987)).
- **The decisive test needs raw voltage around trials.** That means streaming trial-aligned IBL AP data, running v2.2
  on it, and decoding real crossings against real sorting. No trial-aligned raw voltage is cached; the cached IBL
  windows are 2 s stretches without trials.

**What it does say for hardware:**
- If a chip decodes from crossings, false-event control matters more than recall gains.
- Sorting buys only a few points when detection is clean.
- A cheap "amplitude feature" path, sending each event's trough amplitude with its count, is worth testing before any
  on-chip sorting.

## 2. Where v2.2 still loses weak spikes (`scripts/phase16/miss16.py`, dev, raw rates)

| Injected amplitude | Detected | Gate rejected | Wrong contact (60-150 um) | Never crossed 3 sigma | NMS removed |
|---|---|---|---|---|---|
| 3-4 sigma | 0.47 | **0.26** | 0.14 | 0.12 | 0.00 |
| 4-5 sigma | 0.73 | 0.13 | 0.08 | 0.06 | 0.00 |
| 5-7 sigma | 0.88 | 0.05 | 0.06 | 0.01 | 0.00 |

- Spikes that never crossed showed a median trough of only 2.2-2.3 sigma at their contact, because noise cancelled
  them. A single-contact threshold cannot recover these.
- The NMS merge loses nothing.

## 3. A stronger gate (`scripts/phase16/gate16.py`, dev, leave-one-session-out)

Same labels as v2.2 (hybrid-injected 3-4 sigma spikes vs non-spike candidates):

| Features / model | AUC | Recall at 5% of negatives | Per-session AUC |
|---|---|---|---|
| 3 contacts x 32 samples, logistic (v2.2) | 0.775 | 0.467 | 0.57-0.88 |
| 5 contacts x 32, logistic | 0.799 | 0.516 | |
| 3 contacts x 32, MLP (64 hidden) | 0.846 | 0.567 | |
| **5 contacts x 32, MLP (64 hidden)** | **0.868** | **0.624** | 0.78-0.93, every session above v2.2 |
| 5 contacts x 45, MLP | 0.858 | 0.619 | |

A one-hidden-layer MLP on 5 contacts lifts held-out-session recall at a fixed false rate by about 16 points. It
attacks the largest loss in section 2. It costs about 10k MAC per sub-threshold candidate, against 96 for the
logistic gate. That is still event-rate, roughly 15 M MAC/s per 32 contacts at 1-1.5k candidates/s.

## Ranked next steps for the detector

1. **detector-v2.3 with the 5-contact MLP gate.**
   - Because the select and locked insertions are used, this needs **new IBL insertions** (download more public
     sessions), with the same rule-first protocol.
   - Then quantize the MLP (int8) and write a bit-accurate reference for the RTL agent.
2. **Contact re-assignment after detection.** Move each event to the contact with the deepest trough among it and
   its neighbours, or interpolate the position. This targets the 14% "wrong contact" share at 3-4 sigma. It is cheap
   and may also help localization.
3. **A neighbour-sum candidate source used only below threshold.** The matched filter with neighbour weighting
   raised dev recall but hurt large spikes. Using it only to propose extra 2.5-3 sigma candidates for the gate would
   target the 12% that never cross, without touching large spikes.
4. **Not worth pursuing here:** ZCA whitening (hurt in every configuration) and further NMS work (loses nothing).

Literature matches this direction:
- Learned detectors trained on simulated or hybrid data are the main route to low-SNR gains:
  [SimSort](https://arxiv.org/html/2502.03198v2) and YASS.
- A weakly supervised CNN detector has been trained on Allen Neuropixels data
  ([Kravchenko 2026 thesis](https://repositum.tuwien.at/handle/20.500.12708/228909)).
- Low-power hardware detectors are being built at 1024 channels
  ([arXiv 2512.08244](https://arxiv.org/pdf/2512.08244)).
- These were seen only as abstracts or snippets and are not verified in full.

## 4. detector-v2.3: the MLP gate, tested properly. Negative result; v2.2 stays.

Rules were written before each run (`detect_rule_v23.json`, then `detect_rule_v23b.json`). Code is in
`scripts/phase16/hybrid23.py`.
- **Dev data:** all 19 insertions used so far, leave-one-session-out, 185 windows.
- **Budget:** false detections no higher than v2.2's on the same windows, so any gain has to come from a better gate,
  not from more false detections.

| Candidate (dev, LOSO) | 3-5 sigma recall | vs v2.2 [95% CI] | False detections vs v2.2 |
|---|---|---|---|
| v2.2 (logistic, 3 contacts) | 0.463 | - | 1.00 |
| v2.3: MLP, 5 contacts, v2.2 labels | 0.433 | -0.030 [-0.041, -0.019], 15/19 sessions lower | 0.96 |
| v2.3b: MLP, corrected labels | 0.469 | +0.006 [-0.004, +0.016] | 1.00 |
| v2.3b: logistic, corrected labels | 0.408 (0.474 at x1.00 with theta 1) | -0.055 | 0.90 |

**Why the gate study misled: the labels.**
- 79% of the "positive" training candidates were echoes of large (>= 5 sigma) injected spikes on neighbouring
  contacts. The large spike's own contact is already kept, and the merge removes the echo.
- Only about 17% were the 2.5-5 sigma spikes the gate exists to rescue.
- A 5-contact MLP is very good at spotting echoes, because it sees the big trough next door. That raised AUC without
  helping detection.
- With the echoes removed, both gates converge on v2.2's curve.

**What this says.**
- At this false-detection budget, every gate lands on almost the same recall-vs-false-detection curve: v2.2, MLP, and
  logistic with either set of labels.
- Either the snippet itself carries little more information, or the benchmark cannot reward a better gate. The
  false-detection count includes real spikes the sorter omitted. A gate that is better at recognising real spikes
  accepts more of those, and is charged for them.
- **Next methodological step:** measure false detections on pure-noise surrogates. These would keep each recording's
  spectrum and cross-contact covariance but contain no spikes, for example phase-randomised noise segments. That
  separates noise-driven false detections from unsorted real spikes. Gate comparisons are not informative until that
  exists.
- The v2.3 locked set is reserved and downloaded but untouched: 7 new insertions Y1-Y7 in
  `split_manifest_v23.json`, plus one insertion skipped for a server error. A future candidate can use it once.

## 5. Noise-only false detections: the benchmark that was missing

Rule `noise_rule.json`; code `scripts/phase16/noise16.py`; results `noise_fd_dev.json` and `noise_fd_curves.json`.

**How the noise copies are made.** Each raw window gets a multivariate phase-randomised surrogate: every frequency is
given one random phase, shared by all 32 contacts.
- This keeps every contact's power spectrum and every cross-spectrum, so common-mode noise and CAR behave as in the
  recording.
- It destroys spikes. In the unit test, injected 10-12 sigma spikes are no longer detected.
- Anything detected on the surrogate is therefore a false alarm for certain.

**Validation** (dev, 185 windows):
- The surrogate's filtered noise sigma is 1.04x the original (5-95%: 1.01-1.16x). It is slightly noisier, because
  spike power stays in the spectrum, which makes it a little conservative.
- On spike-free synthetic noise, the surrogate gives the same false-detection rate as the original.

**What it shows.**
- v2.1 makes **54 noise false detections/s**, while the earlier measure counted 111/s. So about half of what that
  measure called "false" were real spikes the sorter omitted.
- v2.1 reports 258 events/s on real data, so about 79% of its events are spikes.
- v2.2 costs 1.39x v2.1's noise false alarms (75 vs 54/s), not 1.13x.

Recall of injected 3-5 sigma spikes at matched **noise** false detections/s (upper envelope over each gate's
threshold grid, dev, leave-one-session-out):

| Noise FD/s (x v2.1) | Threshold only | v2.2 recipe | Logistic, corrected labels | MLP, v2.2 labels | MLP, corrected labels |
|---|---|---|---|---|---|
| 54 (x1.0) | 0.335 | 0.354 | 0.355 | 0.358 | 0.354 |
| 75 (x1.4, v2.2's point) | 0.360 | 0.465 | 0.470 | 0.469 | 0.465 |
| 108 (x2.0) | 0.401 | 0.505 | 0.503 | **0.525** | 0.515 |
| 162 (x3.0) | 0.444 | 0.539 | 0.544 | **0.570** | 0.556 |

**Conclusions.**
- **Learned gates are far better than lowering the threshold.** At v2.2's operating point they reach 0.47 against
  0.36. This is now shown with false alarms that are certainly false, which strengthens the v2.2 result.
- **At v2.2's operating point every gate ties.** The gate's form does not matter there.
- **When more false alarms are allowed, the 5-contact MLP pulls ahead by +0.02 to +0.03.** It costs about 100x the
  gate arithmetic: roughly 10k against 96 MAC per weak candidate.
- **Correcting the labels did not help.** The echo-trained MLP is slightly better at loose budgets, probably because
  its 5-contact view also helps reject noise.
- **Recommendation: keep v2.2, and don't spend the reserved locked set on the MLP gate.** A gain of +0.02-0.03, only
  at 2-3x the false-alarm rate, is not worth about 100x the gate cost on an implant.
- The losses gates cannot fix are the next target: wrong contact (14% at 3-4 sigma) and spikes that never cross
  3 sigma (12%).
- Future detector rules should set their budget on noise false detections. This benchmark makes that possible.
