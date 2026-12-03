# The cross-mouse transformer decoder

**What it does.** It reads 250 ms of spikes from a mouse's visual cortex and predicts which stimulus the mouse was shown. Most of the model is trained once, on many mice, and then frozen. A new mouse needs only a short calibration.

**Main result.** On 81-way stimulus position in 16 locked test mice, with 1 calibration trial per position, accuracy is **40% pretrained and 16% from scratch**. Guessing gets about 1%. On easy tasks, pretraining does not help (see [Limits](#limits)).

**Status.** Software only; it does not run on the FPGA. Results below are Phase 17. Phase 18 is training now and has no evaluation results yet.

See it working: open [`demo/replay.html`](demo/replay.html) in a browser (download it first, since GitHub shows the code).

## How it works

```mermaid
flowchart LR
  A["Spike counts<br/>neurons x 25 steps of 10 ms"] --> B["Read-in<br/>this mouse's neurons"]
  B --> C["Transformer<br/>8 layers, shared by all mice"]
  C --> D["Average over time"]
  D --> E["Task head<br/>e.g. 81 positions"]
  C --> F["Spike decoder<br/>training only"]
  style B fill:#ffe3dc,stroke:#990f3d,color:#1a1817
  style C fill:#d7eef0,stroke:#0d7680,color:#1a1817
```

Pink is fitted for each new mouse. Blue is pretrained and frozen.

1. **The problem.** Every mouse gives a different set of neurons, so there is no fixed input layout to train on.
2. **Read-in.** Each neuron gets a 64-number description. It starts from things known without any labels: brain area, depth, waveform type and firing rate. A small learned correction is added per neuron. The neurons' activity, weighted by these descriptions, is summed into one 64-number signal per time step. That gives every mouse the same input format.
3. **Transformer.** 8 layers, width 384, 6 attention heads, over the 25 time steps.
4. **Task heads.** One linear layer per task: gratings, natural images, Gabor position, flashes.

| Part | Parameters | New mouse |
|---|---|---|
| Transformer layers | 14,195,712 | frozen |
| Task heads, read-in prior, spike decoder and the rest | 189,629 | frozen |
| **Shared total** | **14,385,341** | frozen |
| Per-neuron correction and bias | median 19,552 per session | fitted |

## How it was trained

**Data:** 141 sessions from 105 mice, all public Allen Institute Neuropixels recordings (Visual Coding, Functional Connectivity, Visual Behavior).

**Three objectives, mixed at random:**

| Objective | Share | Purpose |
|---|---|---|
| Name the stimulus | 50% | the decoding task itself |
| Predict hidden neurons' spikes | 25% | learn structure without labels |
| Practise on a simulated new mouse | 25% | drop some neurons, refit the read-in on 1 to 10 trials per class, then decode |

The spike counts are also randomly resampled, shifted by up to one step and time-warped by up to 10%.

**Test rules:**
- Pretraining, tuning (dev) and test (locked) sets share no mice.
- The rule was written before training, and settings were frozen on dev.
- The locked set was run once.

## Results (locked, balanced accuracy)

**81-way Gabor position**

| Mice | Decoder | 1 trial | 5 trials | 20 trials | Ceiling |
|---|---|---|---|---|---|
| Visual Behavior (16) | from scratch | 0.158 | 0.295 | 0.422 | 0.551 |
| | **pretrained** | **0.400** | **0.488** | **0.517** | |
| Functional Connectivity (6) | from scratch | 0.078 | 0.146 | 0.230 | 0.303 |
| | **pretrained** | **0.194** | **0.249** | **0.264** | |

"Trials" means calibration trials per class. The ceiling is the best standard decoder, cross-validated on the mouse's own full session. "From scratch" is logistic regression on spike counts.

**What else was tested**
- **More pretraining data helps.** 141 sessions beat 32 on both main tasks at every calibration size. On images with 1 trial the gain is +0.113.
- **The two extra objectives help** on images and Gabor position, but not on gratings.
- **Calibrating on one stimulus does not transfer.** Fitting a mouse's read-in on Gabor trials did not help it decode images or gratings.
- **Cost.** 15.4 ms per window on one CPU thread in INT8 (19.2 ms in fp32). INT8 changes accuracy by −0.0002 on average.

## Limits

- **Easy tasks gain little or nothing.** On 8 natural images the from-scratch decoder is ahead with 1 trial (0.847 against 0.809), and the two are within 0.006 of each other from 2 trials on, with the from-scratch decoder still marginally ahead.
- **New mice, but familiar stimuli.** The same stimuli appeared in pretraining, so Phase 17 cannot separate general visual structure from a reused decoder.
- **One training run per setup,** so run-to-run variance is unknown.
- **No comparison with published neural decoders.**
- **Mouse visual cortex, sorted spikes, offline.** Not human, not motor, not live.

## What Phase 18 tests

- **Unseen positions:** 27 of the 81 positions are removed from all pretraining.
- **Stability:** a second random seed.
- **Data scaling:** 25%, 50% and 100% of the pretraining mice.
- **A fresh locked set** of 22 mice.

Runs that miss the cutoff in the rule are reported as not run.

## Where to look

| Topic | File |
|---|---|
| Model code | [`edge/phase17/model17.py`](edge/phase17/model17.py) |
| Training and evaluation | [`scripts/phase17/train17.py`](scripts/phase17/train17.py), [`scripts/phase17/eval17.py`](scripts/phase17/eval17.py) |
| Full locked results, with confidence intervals | [`reports/phase17/scale-results.md`](reports/phase17/scale-results.md) |
| Rule written before training | [`reports/phase17/scale_rule.json`](reports/phase17/scale_rule.json) |
| Phase 18 plan and rule | [`reports/phase18/plan.md`](reports/phase18/plan.md), [`reports/phase18/rule18.json`](reports/phase18/rule18.json) |
| The earlier, smaller models | [`reports/phase16/decode-results.md`](reports/phase16/decode-results.md) |
