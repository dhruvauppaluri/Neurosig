# Phase 17: scaled cross-mouse decoder — locked results

**Bottom line.** Pretraining a 14.4M-parameter transformer on 141 sessions (105 mice) pays off where a new mouse's own few trials are not enough. On 81-class Gabor position, which is hard, it beats the from-scratch baseline in every locked mouse:
- VBN Gabor: **+0.24** balanced accuracy at 1 trial per class, still **+0.10** at 20 (16/16 mice).
- FC Gabor: **+0.12** at 1 trial per class (6/6 mice).

On the easy tasks (8 natural images, 4 grating directions, flashes), the baseline is already near ceiling after a few trials. There pretraining matches it, or **loses slightly** (natural images at k=1: −0.04).

More pretraining data helps clearly (H2). The SSL + meta objectives help on images and Gabor (H3). Calibrating on a generic stimulus does **not** help (H4, negative).

All numbers are from the **locked** set:
- 38 sessions from 22 mice, none seen during pretraining or tuning.
- Run once, with settings frozen on dev beforehand.

The source is `reports/phase17/eval17_summary.json`; per-session files are in `reports/phase17/eval/`.

## Protocol (fixed before training)

The protocol is in `scale_rule.json`: amendment 2 plus the `eval` section. It was written before any training.

**Split.** Seeded and drawn from metadata only, by mouse:

| Set | Mice | Sessions |
|---|---|---|
| Pretrain | 105 | 141 |
| Dev | 12 | 20 |
| Locked | 22 | 38 |

- The locked set is 6 Functional Connectivity (FC) mice and 16 Visual Behavior Neuropixels (VBN) mice (32 sessions).
- All 32 Visual Coding BO1.1 sessions are pretraining-only.

**Calibration.** Each new mouse gets k ∈ {0, 1, 2, 5, 10, 20} labelled trials per class from the first half of its trials (in time order). It is tested on the second half. There are 5 seeds.

**Unit of analysis.** The mouse. A VBN mouse is the mean of its two sessions (familiar and novel image set).

**Statistics.**
- Paired per-mouse bootstrap 95% CIs and Wilcoxon signed-rank tests. With 6 FC mice, the smallest possible Wilcoxon p is 0.031.
- Also reported: k to reach 90% of each mouse's own ceiling. The ceiling is within-session 5-fold CV, best of shrinkage LDA and L2 LR.

**Selection.** For each (method, task family, k), the regularisation was chosen on dev and frozen in `frozen17.json`:
- sha256 prefix `6132876dbe8c0625`
- frozen 2026-11-30 06:43:45
- the locked marker was set at the same time.

**Methods.** The backbone is frozen in every pretrained method; only the new mouse's 64-d unit embeddings D and bias b are fitted.

| Method | What is fitted |
|---|---|
| `pmlr` | L2 softmax on z-scored counts, trained from scratch on the k trials |
| `<run>:readin` | D, b; the pretrained task head is reused |
| `<run>:readin_head` | D, b and a fresh linear head (primary tasks only) |
| `main:gabor_then` | D, b fitted first on the session's Gabor trials through the Gabor head, then decode the target (k = 0) or continue on k target trials |

**Runs.** All are 14.4M shared parameters, trained on one P100 each.

| Run | Data | Objectives | Steps | Time |
|---|---|---|---|---|
| `main` | 141 sessions | supervised 0.5, masked-unit SSL 0.25, simulated-new-mouse meta 0.25 | 84,331 | 10.7 h |
| `bo_only` | 32 BO1.1 sessions | same | 113,830 | 15.1 h |
| `sup_only` | 141 sessions | supervised only | 139,607 | 10.3 h |

All three ran their full cosine schedule inside the 23 h budget.

## Results by task (locked, mean balanced accuracy over mice)

Chance level is given with each task. The ceiling is the mean of each mouse's own full-data within-session CV.

**VBN Gabor position, 81 classes** (16 mice, chance 0.012, ceiling 0.551)

| Method | k=0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.158 | 0.213 | 0.295 | 0.360 | 0.422 |
| `main:readin` | 0.044 | **0.400** | **0.447** | **0.488** | **0.508** | **0.517** |
| `sup_only:readin` | 0.036 | 0.351 | 0.410 | 0.463 | 0.484 | 0.498 |

k to reach 90% of ceiling:
- `main:readin`: 10/16 mice get there (median 4.8 trials per class among those).
- `sup_only:readin`: 8/16.
- `pmlr`: 0/16 within 20 trials.

**FC Gabor position, 81 classes** (6 mice, chance 0.012, ceiling 0.303)

| Method | k=0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.078 | 0.103 | 0.146 | 0.188 | 0.230 |
| `main:readin` | 0.022 | **0.194** | **0.226** | **0.249** | **0.257** | **0.264** |
| `sup_only:readin` | 0.021 | 0.140 | 0.174 | 0.207 | 0.222 | 0.227 |

k to reach 90% of ceiling:
- `main:readin`: 3/6 mice.
- `pmlr` and `sup_only:readin`: 0/6.

**VBN natural images, 8 classes** (16 mice, chance 0.125, ceiling 0.997)

| Method | k=0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | **0.847** | 0.927 | **0.971** | **0.981** | **0.986** |
| `main:readin` | 0.234 | 0.809 | 0.926 | 0.966 | 0.980 | 0.983 |
| `main:readin_head` | – | 0.707 | 0.878 | 0.949 | 0.971 | 0.981 |
| `bo_only:readin_head` | – | 0.594 | 0.769 | 0.908 | 0.954 | 0.971 |
| `sup_only:readin` | 0.194 | 0.716 | 0.867 | 0.949 | 0.972 | 0.981 |
| `sup_only:readin_head` | – | 0.719 | 0.882 | 0.952 | 0.975 | 0.982 |
| `main:gabor_then` | 0.193 | 0.762 | 0.888 | 0.950 | 0.972 | 0.978 |

**FC drifting-grating direction, 4 classes** (6 mice, chance 0.25, ceiling 0.964)

| Method | k=0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.618 | 0.719 | 0.876 | 0.934 | 0.953 |
| `main:readin` | 0.253 | 0.591 | 0.739 | 0.910 | 0.958 | 0.978 |
| `main:readin_head` | – | 0.569 | 0.719 | 0.897 | 0.959 | 0.973 |
| `bo_only:readin_head` | – | 0.499 | 0.628 | 0.853 | 0.930 | 0.964 |
| `sup_only:readin` | 0.305 | 0.623 | 0.748 | 0.913 | 0.957 | 0.978 |
| `sup_only:readin_head` | – | 0.609 | 0.757 | 0.907 | 0.960 | 0.978 |
| `main:gabor_then` | 0.246 | 0.596 | 0.727 | 0.905 | 0.960 | 0.977 |

**Flashes, 2 classes** (easy control, chance 0.5)

| Task | Method | k=0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|
| VBN (16 mice) | `pmlr` | – | 0.987 | 0.997 | 0.999 | 1.000 | 1.000 |
| | `main:readin` | 0.823 | 0.993 | 0.997 | 0.999 | 0.999 | 1.000 |
| FC (6 mice) | `pmlr` | – | 0.849 | 0.910 | 0.979 | 0.983 | 0.993 |
| | `main:readin` | 0.770 | 0.903 | 0.953 | 0.979 | 0.993 | 0.995 |

## Hypotheses (paired per mouse, locked)

Each cell is the mean difference, then the 95% bootstrap CI in brackets, then how many mice were positive. Bold marks a CI that excludes 0.

### H1: pretrained read-in vs from-scratch (`main:readin − pmlr`)

The rule lists primary tasks for H1. Gabor and flash rows are included for context.

| Task | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| VBN images | **−0.038** [−0.058, −0.018] 2/16 | −0.001 [−0.012, 0.012] 7/16 | **−0.005** [−0.008, −0.003] 1/16 | −0.001 [−0.003, 0.001] 5/16 | **−0.002** [−0.004, −0.001] 1/16 |
| FC gratings | −0.027 [−0.086, 0.020] 3/6 | +0.020 [−0.023, 0.066] 3/6 | **+0.034** [0.005, 0.060] 4/6 | **+0.024** [0.011, 0.038] 6/6 | **+0.025** [0.013, 0.037] 6/6 |
| VBN Gabor | **+0.243** [0.223, 0.265] 16/16 | **+0.234** [0.217, 0.252] 16/16 | **+0.193** [0.177, 0.209] 16/16 | **+0.148** [0.133, 0.161] 16/16 | **+0.096** [0.082, 0.109] 16/16 |
| FC Gabor | **+0.116** [0.099, 0.131] 6/6 | **+0.123** [0.105, 0.139] 6/6 | **+0.103** [0.078, 0.122] 6/6 | **+0.069** [0.044, 0.090] 6/6 | **+0.035** [0.018, 0.046] 5/6 |

**Verdict: mixed, and it depends on the task.**
- **Primary tasks (H1 as stated):**
  - Natural images: a small loss at low k (−0.038 at k=1), then a tie by k=2. It stays within 0.005 of the baseline after that.
  - Gratings: a small loss at k=1, then a small, consistent gain from k=5 (6/6 mice at k=10 and 20).
- **Gabor:** a large win at every k.

**What this says about the Part B question.** Part B's natural-image loss came from 118 BO images, and the BO sessions are pretraining-only here, so that exact comparison isn't tested. The 8-image VBN task is the natural-image test, and on it **more data did not make the pretrained read-in beat a from-scratch decoder**. The easy-task baseline is simply too strong.

### H2: more pretraining data (`main:readin_head − bo_only:readin_head`)

| Task | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| VBN images | **+0.113** [0.099, 0.128] 16/16 | **+0.109** [0.094, 0.124] 16/16 | **+0.041** [0.030, 0.055] 16/16 | **+0.018** [0.011, 0.027] 15/16 | **+0.010** [0.006, 0.016] 15/16 |
| FC gratings | **+0.070** [0.045, 0.096] 6/6 | **+0.091** [0.061, 0.120] 6/6 | **+0.044** [0.031, 0.061] 6/6 | **+0.029** [0.016, 0.044] 6/6 | **+0.010** [0.001, 0.021] 5/6 |

**Verdict: supported.** Pretraining on all 141 sessions instead of the 32 BO sessions helps at every k on both primary tasks. The effect is largest at low k (+0.11 on images at k=1).

Part of this is a protocol match: `bo_only` never saw an FC or VBN session.

### H3: SSL + meta objectives (`main:readin − sup_only:readin`)

| Task | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| VBN images | **+0.040** [0.022, 0.057] 13/16 | **+0.093** [0.080, 0.107] 16/16 | **+0.059** [0.047, 0.072] 16/16 | **+0.017** [0.011, 0.024] 16/16 | **+0.007** [0.004, 0.011] 15/16 | **+0.002** [0.001, 0.004] 11/16 |
| FC gratings | **−0.052** [−0.089, −0.019] 1/6 | −0.032 [−0.068, 0.003] 1/6 | −0.008 [−0.027, 0.009] 3/6 | −0.003 [−0.007, 0.001] 3/6 | +0.001 [−0.010, 0.012] 3/6 | −0.000 [−0.007, 0.006] 2/6 |
| VBN Gabor | **+0.008** [0.003, 0.014] 14/16 | **+0.049** [0.043, 0.056] 16/16 | **+0.038** [0.032, 0.043] 16/16 | **+0.024** [0.017, 0.032] 14/16 | **+0.024** [0.016, 0.031] 14/16 | **+0.020** [0.012, 0.028] 15/16 |
| FC Gabor | +0.001 [−0.004, 0.005] 4/6 | **+0.053** [0.043, 0.065] 6/6 | **+0.052** [0.037, 0.066] 6/6 | **+0.042** [0.024, 0.062] 6/6 | **+0.035** [0.014, 0.052] 5/6 |  **+0.037** [0.024, 0.050] 6/6 |
| VBN flash | −0.011 [−0.048, 0.027] 7/16 | **+0.021** [0.015, 0.027] 15/16 | **+0.013** [0.008, 0.018] 14/16 | **+0.005** [0.002, 0.008] 11/16 | +0.001 [0.000, 0.003] 6/16 | **+0.001** [0.000, 0.001] 4/16 |

**Verdict: supported on VBN images and both Gabor tasks; not on FC gratings.**
- On FC gratings, with no labels (k=0), `sup_only`'s prior is better (−0.052). The difference is gone by k=2.
- With a fresh head (`readin_head`), `main` and `sup_only` are about tied on both primary tasks (dev showed the same).
- So the objective gain is in how the pretrained **head** transfers, not in the backbone features alone.
- This compares one training run of each (one seed), so run-to-run variance is not estimated.

### H4: generic-stimulus calibration (`main:gabor_then`)

| Task | vs | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|---|
| VBN images | `main:readin` | **−0.041** 1/16 | **−0.048** 3/16 | **−0.038** 1/16 | **−0.016** 3/16 | **−0.008** 2/16 | **−0.005** 3/16 |
| VBN images | `pmlr` | – | **−0.085** 1/16 | **−0.039** 2/16 | **−0.021** 1/16 | **−0.009** 1/16 | **−0.008** 0/16 |
| FC gratings | `main:readin` | −0.007 3/6 | +0.005 3/6 | −0.013 2/6 | −0.005 2/6 | +0.002 3/6 | −0.001 1/6 |
| FC gratings | `pmlr` | – | −0.023 4/6 | +0.007 3/6 | **+0.029** 4/6 | **+0.026** 6/6 | **+0.023** 6/6 |

**Verdict: negative.**
- Fitting the new mouse's read-in on its Gabor trials first does not help it decode images or gratings.
- At k=0 it is no better than the label-free prior: 0.193 vs 0.234 on images, 0.246 vs 0.253 on gratings.
- On images it is slightly *worse* at every k, in nearly every mouse.
- The read-in learned through the Gabor head does not carry over to the image head.

## Deployment (locked, `main`, k=20, seed 0, primary task)

Measured on 38 sessions.

| Measure | Value |
|---|---|
| fp32 balanced accuracy (mean) | 0.984 |
| INT8 − fp32 balanced accuracy | mean −0.0002 (range −0.0033 to +0.0016) |
| Latency per window, 1 CPU thread (median) | fp32 19.2 ms, INT8 15.4 ms |
| Shared parameters | 14,385,341 |
| New parameters per mouse (D + b) | median 19,552 (range 10,752–29,184) |

The INT8 numbers use PyTorch dynamic quantisation of Linear layers. These are software measurements, not hardware ones.

## Dev vs locked

The main dev conclusions ([dev-results.md](dev-results.md)) held on locked:
- the large Gabor win
- `main` beating `bo_only`
- `main:readin` beating `sup_only:readin` on images and Gabor
- the easy tasks near ceiling

Locked means are within about 0.05 of dev. For example, VBN Gabor `main:readin` at k=1 was 0.368 on dev and 0.400 on locked; at k=20 it was 0.478 on dev and 0.517 on locked.

One small ordering flipped. On VBN images at k=2, `main:readin` led `pmlr` on dev (0.923 vs 0.917) but trails it on locked (0.926 vs 0.927).

## Limits

- **One training run per configuration.** The H2 and H3 differences are paired across mice, but a second seed could shift them.
- **Few FC mice.** There are only 6, so FC CIs are wide, and with n=6 the smallest possible Wilcoxon p is 0.031.
- **Natural images are near ceiling.** With 8 images and a 0.997 ceiling, the baseline reaches 0.97 at k=5. This task cannot show large gains. Part B's harder 118-image BO task is not in the locked set, because all BO sessions were pretraining.
- **Same stimuli as pretraining.** The locked mice are new, but their stimulus sets (VBN G/H images, FC gratings and Gabors) also appear in pretraining. The test is transfer to new neurons, not to new stimuli.
- **Evaluation ran on CPU.** The only GPU node was fully held by another user's jobs, so evaluation used `jobs/eval17_cpu.sbatch`. The method is identical; only the floating-point paths differ slightly.
- **Training speed.** Step totals were fixed from speeds measured under three-way contention. The runs then went about 2× faster, so each finished well inside 23 h. That leaves unused budget, which should go to a longer `main` run.

## Amendments and process notes

- **Amendment 1:** good-unit filter, task list, per-task heads. Amendment 2: runs and the evaluation protocol. Both were made before training (`scale_rule.json`).
- **Three evaluation bugs** were found and fixed in a code test on pretraining-only sessions, before any dev session was opened:
  - label indexing
  - None handling
  - the INT8 fast-path crash
- **No settings changed after the freeze.** The locked set was run exactly once (job 1037717).

## Next

1. **Train `main` longer.** The 23 h budget was half used; a second seed would also give run-to-run variance.
2. **Test on a harder natural-image task.** A held-out set of BO sessions with the 118 images would measure whether scale closes Part B's gap.
3. **Drop the generic-stimulus calibration arm (H4)** as it stands. Any retry needs a shared head across tasks.
