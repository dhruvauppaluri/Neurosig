# Neurosig: showcase

**Dhruva Uppaluri**

A hardware-minded spike detection and localization pipeline, tested on real held-out Neuropixels recordings and run on a Cyclone V FPGA.

This page is the guided tour. Every number here is copied from a file in [`reports/`](reports/), and each section links its source. The charts are drawn by [`scripts/make_figures.py`](scripts/make_figures.py), which reads those report files directly. `make_figures.py --check` fails if a number quoted on this page no longer matches its report. The table of every quoted value and its source file is in [`figures/numbers.json`](figures/numbers.json).

## What is in hardware and what is software only

| Block | Where it runs | Evidence |
|---|---|---|
| Bandpass filter (two biquads, 300–6000 Hz, 32 kHz, Q2.30 integer) | **C5G FPGA** (measured) and Verilator RTL | [C5G validation](reports/c5g-fpga-validation.md) |
| Threshold detector (6σ, thresholds calibrated offline) and event merge | **C5G FPGA** (measured) and Verilator RTL | [C5G validation](reports/c5g-fpga-validation.md), [RTL pipeline](reports/rtl-pipeline-validation.json) |
| Input CRC, channel-order checks, event FIFO, on-chip counters | **C5G FPGA** (measured) | [C5G validation](reports/c5g-fpga-validation.md) |
| 32-feature linear spike-count decoder | **RTL**, simulated (240 stress vectors) and formally proved; not on the board. On one processed Steinmetz session it scores 90.4% test accuracy (integer = float) vs a 69.9% majority baseline | [decoder](reports/neuropixels-decoder.json), [formal](reports/formal-verification.json) |
| `fixed-v1.1` detector: 200–4500 Hz, **median common-average referencing**, 4σ, artifact veto | Integer software model with 116 vector files; **no RTL yet** | [Phase 6](reports/phase6/phase6-validation.md), [contract](docs/phase6-rtl-contract.md) |
| Localization (center-of-mass, template, beamform, weighted scan, robust scan) | Software only (Python `edge/`) | Phases 9–12 below |
| Spike waveforms used for localization | Fetched by the host from the recording at the board's timestamps, not produced by the FPGA | [C5G validation](reports/c5g-fpga-validation.md) |

## How to read the results

- **Rules come first.** Each phase writes its rule and split before running. The data is split into *dev* (to build), *select* (to choose) and *locked* (to test once).
- **"Locked" means evaluated once.** A locked set is never reused to tune anything; the next phase reserves fresh recordings. Earlier-used sets are labelled "previously used".
- **The spike sorter is a reference, not the truth.** On real recordings, "F1" and "precision" measure agreement with spike-sorter output. Every real-data score is shown next to its chance level.
- **Negatives stay in.** Missed targets, worse sessions and superseded conclusions are reported as they are ([`reports/DEPRECATIONS.md`](reports/DEPRECATIONS.md)).

## Pipeline

```mermaid
flowchart LR
  subgraph B32["Board path: 32 kHz (runs on the C5G)"]
    direction LR
    R1["Raw signal<br/>32 ch, 16-bit ADC"] --> F1["Bandpass<br/>300–6000 Hz"] --> N1["(no common-average<br/>referencing on board)"] --> D1["Spike detection<br/>6σ threshold"] --> M1["Event merge"]
  end
  subgraph F30["fixed-v1.1 path: 30 kHz (frozen integer spec)"]
    direction LR
    R2["Raw signal<br/>32 ch, Neuropixels AP"] --> F2["Bandpass<br/>200–4500 Hz"] --> C2["Common-average<br/>referencing (median)"] --> D2["Spike detection<br/>4σ + artifact veto"] --> M2["Event merge"]
  end
  M1 --> E["Events<br/>(sample, channel, amplitude)"]
  M2 --> E
  E --> L["Localization<br/>5 engines"]
  E --> K["Decoding"]
  K -.-> KR["Linear spike-count decoder<br/>(RTL + formal proof)"]

  classDef fpga fill:#2a78d6,stroke:#1d5aa3,color:#ffffff;
  classDef rtl fill:#1baf7a,stroke:#12805a,color:#ffffff;
  classDef sw fill:#f2f1ee,stroke:#a3a29c,color:#0b0b0b;
  classDef note fill:#ffffff,stroke:#a3a29c,stroke-dasharray:4 3,color:#52514e;
  class R1,F1,D1,M1 fpga;
  class KR rtl;
  class R2,F2,C2,D2,M2,E,L,K sw;
  class N1 note;
```

Blue blocks run on the FPGA. Green is RTL that is simulated and proved but not on the board. Grey is software only.
The two detectors differ: the board runs the earlier 32 kHz path, while `fixed-v1.1` is the better real-data detector, frozen as an integer spec but not yet in RTL.

---

## Result 1: the hardware matches the software exactly

![Nine spike events from Python, Verilator and the C5G board, stacked, plus timing error against ground truth](figures/result1_hw_matches_sw.png)

**Takeaway: on the same recording, the Python model, the RTL simulation and the physical board produce the same nine events, each within one sample of the true spike time.**

- **Test:** one seeded MEArec recording, 32 channels, 1 s at 32 kHz (1,024,000 ADC samples).
- **Result:** 9 spikes. Python, Verilator and the board give identical `(sample, channel, signed 24-bit amplitude)` triples in order, with zero missing or extra records.
- **Timing:** against the simulator's ground truth, every event is within one sample (maximum error 0.03125 ms).
- **On-chip throughput:** the board's own counters read 5.991211 clocks per sample. That is the on-chip feed capacity at 50 MHz.
- **End-to-end speed:** the host playback over JTAG took 809.964 s for the 1 s trace. This was an offline playback test, not a real-time link.
- **Real data:** a public 1 s IBL recording window, resampled to 32 kHz, also matched its one-event Python reference on the board. It ran without common-average referencing, so it is a bit-exactness check, not a detection-quality result.

Sources: [`reports/c5g-fpga-validation.md`](reports/c5g-fpga-validation.md), [`reports/rtl-pipeline-validation.json`](reports/rtl-pipeline-validation.json). The board's raw output files are git-ignored. The chart draws the committed RTL event list for all three rows, because the C5G report records that the board matched it exactly.

> **Talking point:** "Bit-exact is the bar. The board doesn't approximate the model; it reproduces it."

## Result 2: detection on real held-out recordings

![F1 against the spike sorter on the locked sessions, with the chance level](figures/result2_detection_f1.png)

**Takeaway: on four insertions never used for design, the detector scores about three times its chance level, and the integer version is as good as floating point.**

- **Test:** the Phase 6 locked set, 4 new IBL insertions (24 windows), evaluated once.
- **F1:** channel-consistent F1 at ±1 ms is 0.498 for detector v2 against a chance level of 0.17. The older 300–6000 Hz band gets 0.487, so v2 adds +0.011 F1, a small but real gain. One session (F) got worse.
- **Integer vs float:** the integer model (`fixed-v1.1`) scores 0.4976, a difference of -0.0003.
- **Event agreement:** on the locked windows, 98.4% of float events are reproduced exactly by the integer model (Jaccard overlap 96.8%). Across all 47 windows the Jaccard overlap is 96.9%.
- **Median vs mean referencing:** replacing the median with a mean costs -4.9 percentage points of recall and -0.011 F1. The mean is not a free hardware simplification.

Source: [`reports/phase6/phase6-validation.md`](reports/phase6/phase6-validation.md) (numbers from `generalization.json`, `float_vs_fixed_locked_v2.json` and `float_vs_fixed_v2.json` in the same folder).

> **Talking point:** "It finds about 45% of the sorter's spikes, at roughly three times chance, and quantization costs nothing measurable."

## Result 3: localization on real data (the headline)

### Within-unit spread on the locked sessions I–L

![Within-unit spread for four localization methods on sessions I to L, next to the null control](figures/result3_localization_IL.png)

**Takeaway: repeated spikes from the same neuron land within about 20–25 µm of each other, while spike-free "null" events scatter by about 73–80 µm.**

| Method | Spread (real spikes) | Null control |
|---|---|---|
| Center-of-mass (`amplitude`) | 24.9 µm | 72.6 µm |
| Template | 22.6 µm | 78.9 µm |
| Beamform | 20.6 µm | 79.9 µm |
| Weighted scan | 20.0 µm | 77.7 µm |

The spread is the median over 101 units of the distance between one unit's estimated positions. The null control re-runs the same units 20 ms later, when no spike is present. Source: [`reports/phase10/phase10-validation.md`](reports/phase10/phase10-validation.md) §4, `final_locked10.json`.

### The static-offset artifact (why the null control matters)

![Raw path versus baseline-subtracted path, real versus null, on the Phase 9 development sessions](figures/result3_offset_artifact.png)

**Takeaway: the raw path looked impressively stable, but spike-free null events were just as "stable", so the stability came from static channel offsets, not from spikes.**

- **Before:** on raw snippets, center-of-mass spread is 7.4 µm for real spikes and 6.6 µm for null events. That is indistinguishable.
- **After:** with pre-event baseline subtraction, real spikes are 2.4–3.7× tighter than null across the four methods (dev sessions A–C, 89 units). The Phase 9 report rounds this to "3–4×".
- **Fresh data:** the same check on the I–L locked set gives raw weighted scan 6.2 µm real vs 6.8 µm null.
- **Consequence:** every earlier raw-path stability number was marked unvalidated in [`DEPRECATIONS.md`](reports/DEPRECATIONS.md).

Source: [`reports/phase9/phase9-validation.md`](reports/phase9/phase9-validation.md) §2, `dev_comparison.json`.

### Extras

- **Synthetic accuracy with known positions:** on the monopole benchmark the median error for every method is 16–19 µm. Center-of-mass 16.6, template 18.7, beamform 16.4, weighted scan 16.8, robust scan 16.3 µm ([`localization-benchmark-v3.json`](reports/localization-benchmark-v3.json)).
- **Strong neurons:** units the IBL pipeline labels "good" localize at 4–11 µm in all 12 sessions, including the hard ones ([Phase 11](reports/phase11/phase11-validation.md) §3). The hard sessions are hard because their units are weak, not because the localizer fails.
- **Pooling spikes per neuron:** averaging N spikes per unit cuts disagreement from 17.8 µm (N=1) by 61% at N=5 and 90% at N=50, on the Phase 12 final sessions Q–S. This is offline and sorter-assisted, and early and late pools in a session disagree more than random pools, a sign of drift ([Phase 12](reports/phase12/phase12-validation.md) §1).

![Disagreement between disjoint pools as more spikes are pooled per unit](figures/result3_pooling.png)

**Takeaway: one spike gives a rough position, but a handful of spikes from the same neuron pins it down to a few microns.**

**Honest caveat: stability is not accuracy.** No independent ground truth for neuron position exists on real data. Phase 12 found that weighted scan, the tightest method above, is biased by 45–58 µm on biophysical simulations it was not designed for ([Phase 12](reports/phase12/phase12-validation.md), [`DEPRECATIONS.md`](reports/DEPRECATIONS.md)). Consistency says the estimate is repeatable. It does not say the estimate is in the right place.

> **Talking point:** "The most important result here is a control. A null test caught a beautiful number that was an artifact."

---

## Engineering decisions

- **Truncation, not rounding, in the filter feedback.**
  - *Why:* round-to-nearest left a 127-code zero-input limit cycle in the 32 kHz board model, so the output never settled to zero ([`scripts/fixed_point_model.py`](scripts/fixed_point_model.py), README).
  - *Same rule on the other path:* the `fixed-v1.1` contract sees the same effect (a persistent 0.595 µV cycle) and makes truncation mandatory.
  - *Cost:* a known +0.12% gain.
- **Timing closure: 2.84 MHz to 50 MHz.**
  - *Starting point:* the first full build had a 32-slot combinational event merger with 338 logic levels. It reached 2.84 MHz and was never programmed.
  - *Fixes:* clocking the merger, deriving frame completion from the channel counter, and pipelining the biquad state read and multiply-accumulate.
  - *Result:* the final build meets 50 MHz with +5.050 ns slack on 15,097 ALMs (52% of the device). One attempted fix, static per-channel register enables, did not close the path.

![Worst setup slack across successive C5G builds](figures/timing_closure.png)

**Takeaway: four of six builds failed timing; restructuring the merger and pipelining the filter closed it with margin.**

- **`fixed-v1.1`: an integer spec before any RTL.**
  - *What it pins down:* every width, rounding, saturation and reset rule ([contract](docs/phase6-rtl-contract.md)).
  - *Checks:* it ships 116 vector files with every intermediate stage, and 103 independent oracle tests agree with it bit for bit.
  - *Bugs it caught:* the review found three specification slips in `fixed-v1`, all fixed and regression-tested.
- **Formal proofs on the control logic.**
  - *What's proved:* SVA k-induction proves the biquad controller's handshake, backpressure and reset behaviour, and the decoder's score contract ([`formal-verification.json`](reports/formal-verification.json)).
  - *What's not:* the Q2.30 multiply-accumulate and the full pipeline are explicitly listed as not proved.

## Bugs caught

| What it was | How it was found | What changed |
|---|---|---|
| **Clock mismatch:** sorter times (session clock) compared with raw samples (probe clock), off by up to 31 ms | Re-deriving the Phase 3–4 numbers in Phase 6; the old code with the old clock reproduced the published numbers exactly | First-insertion recall 0.490 → 0.682; detector-decode result withdrawn |
| **Off-center snippets:** waveforms cut 1.5 ms (median) from the spike peak | Phase 9 waveform-alignment check after the clock fix | Localization disagreement 41/80/62/42 → 22/20/19/23 µm; old method ranking deprecated |
| **Static-offset artifact:** raw-path "stability" matched by spike-free events | Phase 9 null control (+20 ms shifted events) | All raw-path stability numbers marked unvalidated; baseline subtraction made mandatory |

Full list, with the original reports kept unchanged: [`reports/DEPRECATIONS.md`](reports/DEPRECATIONS.md).

## Limits and next steps

**Limits**
- **Scope:** 32 channels, with no analog front end and no chip layout.
- **What's on the board:** only the 32 kHz detector. The better detector (`fixed-v1.1`, with median common-average referencing) and all localization are software only.
- **Faint spikes:** spikes at 3–4σ are missed; they are ~20% of reference spikes, and no tested change in Phase 6 recovered them.
- **Targets missed:** the -25% event-level spread targets were missed on fresh data: -9.5% in Phase 9 and -4.3% in Phase 10. Phase 12 met a 25% reduction only by pooling spikes per unit offline.
- **Real-time link:** the JTAG playback is far slower than real time; only the on-chip feed rate was measured.

**Next steps**
- **Detector RTL:** implement `fixed-v1.1` in RTL, starting with median common-average referencing, and check it against the 116 vector files.
- **On-chip localization:** an integer center-of-mass, the cheapest of the five engines.
- **Paper:** a write-up.

## Work in progress on other branches

These are not on `main` yet and are reported here as pointers.

- **Phase 16 (branch `phase16-detect-decode`, commit `013685f`):**
  - *Detector v2.2:* adds a learned gate for 3–4σ candidates. On a fresh locked set, injected-spike recall at 3–5σ rises from 0.294 to 0.410, and every session is positive. It is float only, with no integer model or RTL yet ([detect-results.md](https://github.com/dhruvauppaluri/Neurosig/blob/013685f/reports/phase16/detect-results.md)).
  - *Learned decoders:* also on that branch ([decode-results.md](https://github.com/dhruvauppaluri/Neurosig/blob/013685f/reports/phase16/decode-results.md)).
- **Phase 17 (same branch, commit `ccec65d`):** a transformer pretrained on 105 mice, then calibrated on new ones. Software only.
  - *Result:* on 81-way stimulus position in 16 locked Visual Behavior mice, with 1 calibration trial per position, balanced accuracy is 0.400 pretrained against 0.158 from scratch (chance about 0.012). Pretrained is better in all 16 mice.
  - *Limits:* it does not help on easy tasks. On 8 natural images with 1 trial, the from-scratch decoder is ahead (0.847 against 0.809). The test mice are new, but their stimuli also appeared in pretraining.
  - *Read more:* [model overview](https://github.com/dhruvauppaluri/Neurosig/blob/ccec65d/MODEL.md), [locked results](https://github.com/dhruvauppaluri/Neurosig/blob/ccec65d/reports/phase17/scale-results.md).
- **Phase 18:** tests stimulus positions left out of pretraining. Training now, no evaluation results yet.

## Reproduce

```bash
bash scripts/setup.sh
```

```bash
.venv/bin/python scripts/run_regression.py --no-realdata
```

```bash
.venv/bin/python scripts/make_figures.py
```

```bash
.venv/bin/python scripts/make_figures.py --check
```

The regression is the same one CI runs (no FPGA, no downloads). Tests that need git-ignored real recordings report `missing_dataset` instead of passing. Full reports: [`reports/`](reports/); project overview: [`README.md`](README.md).
