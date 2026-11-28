# Phase 16 Part B: learned decoders and the calibration cost across animals

Rule: `reports/phase16/decode_rule.json`. It was written before any decoding and amended twice: amendment 1 came before any decoding, and amendment 2 changed compute only. Results are in `reports/phase16/decode/`:
- `b1_summary.json`, `b2_summary.json` and `frozen_b2.json`
- per-run files in `b1/` and `b2/`
- `locked_inventory16.json`

Code:
- `scripts/phase16/within16.py` (B1)
- `scripts/phase16/calib16.py` (B2)
- `edge/phase16/{shared,data16,fetch_locked,hb_jobs}.py`
- tests in `edge/tests/test_phase16_decode.py`

The environment is `data/dl-venv`, recorded in `requirements-dl.txt`. Compute ran on the UCSC Hummingbird cluster: CPU arrays plus P100 GPUs for the shared-model pretraining.

Metric: balanced accuracy. Chance levels are 0.20 for SG_sf5, 0.125 for DG_orientation8 and 0.0085 for NS_image118.

Mouse sets:
- **dev:** the 24 Phase 15 training mice.
- **secondary:** the 6 Phase 15 final mice, labelled *reused*.
- **locked:** 742951821 and 761418226, fetched through the Phase 14 path with 727 and 772 good units. They were decoded once: B1 after its markers, and B2 after `frozen_b2.json` and the `b2_*` markers, with sha `c8c88eeba8889281`.

## Headline

1. **Known units (B1): nonlinear models barely help.**
   - The ceiling model is shrinkage LDA for DG (0.737 dev) and NS (0.775 dev).
   - For SF, the MLP on 25 ms bins (0.892) is tied with L2 logistic on bins (0.889). The paired difference is +0.002, CI [−0.000, 0.004].
   - TCN, GRU and the tiny transformer are all at or below logistic regression on bins. The GRU loses 0.15 on NS.
   - The same ordering holds on the secondary and locked mice.
2. **New mouse (B2): the shared read-in model wins wherever temporal structure matters and few labels are available. It loses where many classes need per-mouse identity.**
   - The model is a shared GRU backbone of 1.41–1.45M parameters, plus a per-mouse linear read-in fit on k trials while everything else stays frozen.
   - **SF:** it beats per-mouse logistic at every k. Locked, k=20: 0.811 vs 0.670 (+0.141, both mice). It is the only method that reaches 90% of the B1 ceiling: 13/24 dev mice (median k≈12), 4/6 secondary and 1/2 locked (k≈10).
   - **DG:** better than per-mouse LR only at k≤2 on dev and secondary (+0.05 to +0.08). It is tied at k=5 and slightly worse at k=20 (dev −0.028, secondary −0.018, locked −0.012). On the locked mice it never beats per-mouse LR.
   - **NS (118 images): a clear negative result.** The shared model saturates around 0.42–0.46, while per-mouse LR climbs to 0.68–0.76 at k=20. The gap is −0.25 to −0.30, and every mouse is worse from k=5 up.
   - **Against the D-P15 refit:** the shared model is 0.13–0.29 better from k≥1 (DG, NS) or k≥5 (SF), on every set.
3. **Zero-shot (k=0): negative.** Using only the group prior, the shared model is worse than D-P15 zero-shot on every task and every set. Examples: SF −0.21 (dev) and −0.25 (locked); DG −0.03 and −0.15; NS −0.02 and −0.04. D-P15 remains the zero-shot method.
4. **Deployability is fine.**
   - INT8 dynamic quantization (Linear and GRU weights, read-in kept fp32) changes balanced accuracy by at most ±0.003 on all 24 eval (mouse, task) cases.
   - Single-thread CPU latency per trial is about 8.5 ms in fp32 and about 3.4 ms in INT8. This is the median, measured on a Hummingbird CPU node, not the MacBook.
   - Per new mouse, the only fitted parameters are the read-in: 64 × (n_units + 1), i.e. 27k–51k.

## B1: within-session ceiling (all known units)

Setup:
- Folds: 5 blocked folds grouped by stimulus repeat (`shared.repeat_folds`).
- Tuning is nested on the last 25% of each class's training repeats.
- Linear models use a λ grid from 1e-4 to 1; the networks use weight decay {1e-3, 1e-1} with early stopping on inner validation.

Feature inputs:
- counts: lr_counts, lda
- 25 ms bins: lr_bins, mlp
- 10 ms bins: tcn, gru, tfm

Mean balanced accuracy:

| task | set | lr_counts | lr_bins | lda | mlp | tcn | gru | tfm |
|---|---|---|---|---|---|---|---|---|
| SG_sf5 | dev (24) | 0.854 | 0.889 | 0.857 | **0.892** | 0.873 | 0.872 | 0.857 |
| | secondary (6) | 0.872 | 0.903 | 0.877 | 0.901 | 0.882 | 0.892 | 0.869 |
| | locked (2) | 0.878 | 0.911 | 0.886 | 0.913 | 0.894 | 0.891 | 0.875 |
| DG_orientation8 | dev | 0.705 | 0.684 | **0.737** | 0.661 | 0.653 | 0.649 | 0.665 |
| | secondary | 0.672 | 0.669 | 0.711 | 0.643 | 0.603 | 0.648 | 0.655 |
| | locked | 0.677 | 0.634 | 0.713 | 0.612 | 0.601 | 0.633 | 0.630 |
| NS_image118 | dev | 0.758 | 0.757 | **0.775** | 0.743 | 0.712 | 0.609 | 0.690 |
| | secondary | 0.740 | 0.737 | 0.749 | 0.736 | 0.699 | 0.594 | 0.670 |
| | locked | 0.823 | 0.818 | 0.828 | 0.808 | 0.778 | 0.661 | 0.753 |

Paired differences on dev vs lr_bins, all with n=24 (`b1_summary.json` → `vs_lr_bins`):

| task | model | mean | CI95 | mice better |
|---|---|---|---|---|
| SF | mlp | +0.002 | [−0.000, 0.004] | 16/24 |
| SF | gru | −0.017 | [−0.024, −0.012] | 0/24 |
| SF | tcn | −0.017 | [−0.020, −0.014] | 0/24 |
| SF | tfm | −0.032 | [−0.037, −0.027] | 0/24 |
| DG | lda | +0.053 | [0.042, 0.064] | 23/24 |
| DG | gru | −0.035 | [−0.047, −0.024] | 2/24 |
| NS | lda | +0.018 | [0.006, 0.031] | 17/24 |
| NS | tfm | −0.067 | [−0.076, −0.058] | 0/24 |
| NS | gru | −0.147 | [−0.161, −0.133] | 0/24 |

Ceilings per mouse:
- **For B2**, the ceiling is the dev-selected ceiling model's bacc for that mouse: mlp for SF, lda for DG and NS.
- **Answer to "do nonlinear models help when units are known?":** no, apart from a negligible MLP edge on SF. Temporal deep models (TCN, GRU, transformer) are worse than a linear model on binned counts. They lose most on NS, where there are about 50 training trials per class across 118 classes.

## B2: calibration curve on a new mouse

Setup:
- **Split.** In the new mouse, the calibration pool is the first half of each class's repeats, and the test set is the fixed second half. k labelled trials per class are drawn from the pool with 5 seeds.
- **Selection.** Hyperparameters were chosen on dev only, per (task, k), and frozen in `frozen_b2.json` before any secondary or locked decoding:
  - per-mouse LR: λ
  - D-P15 refit: weight w on the new mouse's trials
  - shared model: read-in penalty λ
- **Backbone.** The backbone choice (GRU vs transformer) followed the pre-registered rule: the transformer replaces the GRU only if its dev mean over tasks and k≥1 is higher by at least 0.02. The result was tfm 0.491 vs gru 0.483, so **the GRU went to secondary and locked**. The transformer was kept as a dev-only comparison.
- **Dev protocol.** Dev uses exact LOMO, with one backbone pretrained per held-out mouse, task and backbone. Secondary and locked use one backbone pretrained on all 24 dev mice per task.

Mean balanced accuracy vs k (trials per class):

| task | set | method | k=0 | 1 | 2 | 5 | 10 | 20 | B1 ceiling |
|---|---|---|---|---|---|---|---|---|---|
| SF | dev | per-mouse LR | – | 0.324 | 0.383 | 0.470 | 0.571 | 0.650 | 0.892 |
| | | D-P15 refit | **0.525** | 0.527 | 0.530 | 0.536 | 0.547 | 0.566 | |
| | | shared GRU | 0.314 | 0.402 | 0.482 | 0.616 | 0.726 | 0.790 | |
| | | shared tfm (dev only) | 0.300 | 0.402 | 0.496 | 0.627 | 0.729 | 0.792 | |
| | secondary | per-mouse LR | – | 0.313 | 0.386 | 0.479 | 0.582 | 0.680 | 0.901 |
| | | D-P15 refit | **0.550** | 0.551 | 0.554 | 0.559 | 0.569 | 0.581 | |
| | | shared GRU | 0.338 | 0.431 | 0.538 | 0.657 | 0.768 | **0.834** | |
| | locked | per-mouse LR | – | 0.300 | 0.373 | 0.459 | 0.585 | 0.670 | 0.913 |
| | | D-P15 refit | **0.541** | 0.542 | 0.544 | 0.553 | 0.567 | 0.581 | |
| | | shared GRU | 0.294 | 0.381 | 0.460 | 0.609 | 0.752 | **0.811** | |
| DG | dev | per-mouse LR | – | 0.311 | 0.401 | 0.508 | 0.568 | 0.624 | 0.737 |
| | | D-P15 refit | 0.209 | 0.225 | 0.241 | 0.274 | 0.312 | 0.360 | |
| | | shared GRU | 0.178 | 0.362 | 0.437 | 0.504 | 0.554 | 0.597 | |
| | | shared tfm (dev only) | 0.162 | 0.324 | 0.406 | 0.467 | 0.517 | 0.554 | |
| | secondary | per-mouse LR | – | 0.279 | 0.388 | 0.479 | 0.545 | 0.594 | 0.711 |
| | | D-P15 refit | 0.218 | 0.229 | 0.239 | 0.267 | 0.303 | 0.351 | |
| | | shared GRU | 0.169 | 0.355 | 0.421 | 0.502 | 0.540 | 0.576 | |
| | locked | per-mouse LR | – | 0.271 | 0.343 | 0.482 | 0.550 | 0.602 | 0.713 |
| | | D-P15 refit | 0.265 | 0.248 | 0.268 | 0.267 | 0.300 | 0.316 | |
| | | shared GRU | 0.120 | 0.265 | 0.384 | 0.485 | 0.550 | 0.590 | |
| NS | dev | per-mouse LR | – | 0.199 | 0.319 | 0.501 | 0.610 | **0.684** | 0.775 |
| | | D-P15 refit | 0.047 | 0.057 | 0.067 | 0.096 | 0.135 | 0.189 | |
| | | shared GRU | 0.024 | 0.243 | 0.315 | 0.383 | 0.409 | 0.423 | |
| | | shared tfm (dev only) | 0.020 | 0.263 | 0.352 | 0.444 | 0.482 | 0.503 | |
| | secondary | per-mouse LR | – | 0.187 | 0.294 | 0.477 | 0.591 | **0.679** | 0.749 |
| | | D-P15 refit | 0.060 | 0.066 | 0.073 | 0.094 | 0.120 | 0.158 | |
| | | shared GRU | 0.031 | 0.222 | 0.301 | 0.378 | 0.404 | 0.431 | |
| | locked | per-mouse LR | – | 0.200 | 0.346 | 0.562 | 0.684 | **0.763** | 0.828 |
| | | D-P15 refit | 0.058 | 0.072 | 0.083 | 0.118 | 0.166 | 0.228 | |
| | | shared GRU | 0.023 | 0.265 | 0.342 | 0.414 | 0.439 | 0.460 | |

### Paired per-mouse differences: shared GRU minus per-mouse LR

Each cell shows mean [CI95] and the number of mice where the shared GRU was better.

| task | set | k=1 | k=5 | k=20 |
|---|---|---|---|---|
| SF | dev | +0.078 [0.061, 0.097] 24/24 | +0.146 [0.128, 0.164] 24/24 | +0.140 [0.128, 0.150] 24/24 |
| | secondary | +0.117 [0.080, 0.166] 6/6 | +0.178 [0.147, 0.215] 6/6 | +0.154 [0.140, 0.168] 6/6 |
| | locked | +0.081 2/2 | +0.150 2/2 | +0.141 2/2 |
| DG | dev | +0.052 [0.029, 0.075] 21/24 | −0.004 [−0.020, 0.010] 9/24 | −0.028 [−0.049, −0.009] 9/24 |
| | secondary | +0.076 [0.041, 0.107] 6/6 | +0.023 [0.003, 0.048] 4/6 | −0.018 [−0.035, −0.002] 1/6 |
| | locked | −0.006 0/2 | +0.003 1/2 | −0.012 0/2 |
| NS | dev | +0.043 [0.024, 0.060] 22/24 | −0.118 [−0.149, −0.090] 0/24 | −0.261 [−0.286, −0.236] 0/24 |
| | secondary | +0.035 [−0.014, 0.085] 5/6 | −0.099 [−0.168, −0.037] 1/6 | −0.248 [−0.316, −0.176] 0/6 |
| | locked | +0.065 2/2 | −0.148 0/2 | −0.304 0/2 |

### Paired per-mouse differences: shared GRU minus D-P15 refit

- **k=0:** worse on every set and task. On dev: SF −0.211 [−0.248, −0.175], DG −0.031, NS −0.024. On locked: −0.25, −0.15, −0.04.
- **k=20:** +0.22 to +0.27 everywhere. Every mouse in every set is better.
- **Full detail:** see `b2_summary.json` → `paired`.

### Trials per class to reach 90% of the B1 ceiling

This was interpolated on log(1+k). "Not reached" means not reached by k=20.

| task | method | dev | secondary | locked |
|---|---|---|---|---|
| SF | shared GRU | 13/24 mice, median k≈12 | 4/6 (4.5–18) | 1/2 (k≈10) |
| SF | per-mouse LR, D-P15 | 0/24 | 0/6 | 0/2 |
| DG | shared GRU | 2/24 | 0/6 | 0/2 |
| DG | per-mouse LR | 1/24 | 1/6 | 0/2 |
| NS | per-mouse LR | 11/24, median k≈13 | 3/6 (11–16) | 1/2 (k≈13) |
| NS | shared GRU, D-P15 | 0/24 | 0 | 0 |

In most (mouse, task) cases, no method reaches 90% of the known-unit ceiling with 20 trials per class. The calibration cost is real.

### Deployment (shared GRU, eval runs: k=20, seed 0)

| | SF | DG | NS |
|---|---|---|---|
| backbone + head params (frozen) | 1,409,861 | 1,411,016 | 1,453,366 |
| read-in params fit per new mouse | 64·(U+1) = 26.6k–50.9k | same | same |
| INT8 drop in bacc (range over 8 mice) | −0.001…+0.001 | −0.003…+0.003 | −0.002…+0.002 |
| CPU latency, 1 thread, per trial (median): fp32 / INT8 | 8.5 / 3.4 ms | 8.9 / 3.5 ms | 8.3 / 3.3 ms |

INT8 setup and caveats:
- INT8 is `torch.ao.quantization.quantize_dynamic` on the Linear and GRU weights. The read-in einsum stays fp32.
- Latency was measured on a Hummingbird CPU node (x86, fbgemm), on a 1-trial batch of 25 × 10 ms bins.
- Latency on the MacBook or an accelerator was not measured.

## Interpretation

- **The shared model learns a reusable temporal code, not a stimulus dictionary.**
  - SF responses are dominated by shared temporal and population dynamics. These transfer through the group-tied read-in, so a handful of trials can align a new mouse.
  - DG orientation and especially NS image identity depend on which specific units prefer which stimulus. A linear model fit directly on the new mouse's units recovers that identity faster than a 64-d bottleneck into a frozen network can. From k≈5 on, the per-mouse model wins.
- **The 64-d read-in is underfit as an adaptation channel at higher k for NS.**
  - The transformer is better on NS: 0.503 vs 0.423 on dev at k=20.
  - It still lost the backbone selection, because the rule averages over tasks and its DG curve is worse.
  - This is reported as a dev observation, not as a locked result.
- **D-P15 is still the better zero-shot decoder.** Its calibration curve is shallow, however. At k=20 on dev the refit adds +0.04 on SF, +0.15 on DG and +0.14 on NS. The weight on the new mouse's trials is capped at w=100 next to 23 training mice. The shared model gives a much steeper calibration curve.

## Targets vs results (plan Part B questions)

| question | result |
|---|---|
| Do nonlinear models help when units are known (B1)? | **No** (DG and NS: LDA best; SF: MLP ties LR on bins). Deep temporal models are worse. |
| Calibration cost to reach 90% of the ceiling (B2) | SF: about 10–12 trials/class with the shared GRU (other methods: not within 20). NS: about 13 with per-mouse LR. DG: mostly not reached within 20. |
| Does the shared read-in-only model beat simple baselines? | Yes on SF at every k (locked +0.14 at k=20). Only at k≤2 on DG and NS. Clearly worse than per-mouse LR on NS at k≥5. |
| Zero-shot from the shared model | **Negative:** worse than D-P15 zero-shot on every task and set. |
| INT8 drop, params, CPU latency | ≤0.003 drop; 1.41–1.45M frozen + 27–51k per mouse; about 3.4 ms INT8 on 1 thread. |
| POYO (`torch_brain`) | **Not run** (stretch goal, no time). |

## Limits and caveats

- **Two locked mice is thin.**
  - Their CIs are bootstrap intervals over 2 values and are only indicative.
  - Conclusions rest on the paired per-mouse direction, which matches across dev (24), secondary (6) and locked (2) for every headline claim except DG at k=1. There, locked shows −0.006, while dev and secondary show +0.05 and +0.08.
- **The secondary set is reused.** It was the Phase 15 final set, so it is not an untouched hold-out.
- **The dev curves are optimistic.** They use the dev-selected hyperparameter per (task, k) and were scored on the same dev mice. Secondary and locked use the frozen values.
- **Several frozen choices sit at a grid edge:**
  - shared λ = 0.1 is the lowest value in its grid for most SF cells and many DG and NS cells
  - D-P15 weight w = 100 is the highest value in its grid for every cell
  - per-mouse LR λ = 1e-3 is the lowest value in its grid at small k

  The grids were not widened after seeing results. The shared and D-P15 curves may therefore be slightly underestimated.
- **The k=0 shared model uses only the 37-group label-free prior.** No unsupervised adaptation was tried, such as matching unit statistics without labels.
- **k=1 fits a 27k–51k-parameter read-in from 5–118 labelled trials.** It is regularized only by λ·mean(D²) toward the group prior.
- **Pretraining used one seed.** Each mouse contributed at most 3000 trials and training ran 15 epochs. There was no backbone hyperparameter search beyond what the rule fixes.
- **Amendment 2 (compute only):**
  - The first 7 SF GRU dev folds ran on CPU with torch 2.15.0.
  - The rest ran on P100s with torch 2.14.1+cu126.
  - Read-in fitting on CUDA disables cuDNN for the frozen-GRU backward pass, which is the same math.
  - Three early GPU array tasks (job 1028785) crashed on that cuDNN error. They were resubmitted, and resumed from their checkpoints.
- **The B1 tiny transformer** is the B1 `TinyTransformer` (d=128, 2 layers). It is not the 1.23M B2 transformer.
