# Phase 18 plan: train it properly, test it fairly (deadline: Friday 2026-12-04)

**Draft, 2026-11-30.** Nothing has run yet. The binding rule is `reports/phase18/rule18.json`, written before any training. Where this draft and the rule differ, the rule wins.

**Changes made when the rule was written:**
- Image set H is **not** held out; the held-out Gabor positions are the generalisation test.
- The Gabor sampling floor is dropped. Square-root sampling already gives Gabor 38–63% of batches, and FC Gabor's monitor score of 0.31 is simply its ceiling (0.30).
- Regularisation is **fixed before training**, with no dev selection: model methods use λ = 0.1, Phase 17's most frequent choice (dev scores were flat across λ); pmlr uses Phase 17's frozen choices, which carry over because pmlr does not depend on the model. Dev becomes a sanity check only.
- **Compute:** an RTX 5070 Ti (the user's PC, over SSH into WSL2) is the main training GPU. Hummingbird's P100, free from 2026-12-02 06:55, is the backup. A run enters the locked evaluation only if it completes all 140k steps by 2026-12-03 19:30 PST (amendments 1 and 3 in the rule; it was 06:00, then 18:00).

## What Friday needs

Phase 17 found a large, consistent win on hard decoding (81-way Gabor position) and a tie or small loss on easy tasks. It left three gaps that a technical audience will ask about:

1. **"Does it generalise, or does it just reuse a decoder for stimuli it has already seen?"** In Phase 17 every test stimulus also appeared in pretraining.
2. **"Is the win stable?"** Each configuration had one training run, and the model got half its budget.
3. **"Will more data keep helping?"** There was only one comparison: 32 vs 141 sessions.

Phase 18 answers all three on a **fresh locked set**, with a model trained for its full budget.

## Design

### 1. A fresh locked set, carved out before training

The Phase 17 locked mice are used up. Every Phase 18 model is retrained from scratch, so new locked mice can be drawn from the Phase 17 *pretraining* pool: no Phase 18 model will see them, and no evaluation result of theirs exists.

| Set | Phase 18 contents |
|---|---|
| Locked | about 22 mice drawn by seed from the Phase 17 pretraining pool, using metadata only. The FC/VBN mix matches Phase 17 (about 6 FC, 16 VBN). Never opened until the single locked run |
| Dev | the same 12 dev mice as Phase 17 (tuning only) |
| Pretrain | the rest of Phase 17's pretraining pool, **plus the 22 Phase 17 locked mice**. Training on mice that were once tested is allowed; it is testing on trained mice that is not. Size stays about 105 mice |

The BO1.1 sessions stay pretraining-only, as before.

### 2. Held-out stimuli (generalisation)

**Gabor positions.** A seeded, fixed subset of **27 of the 81 positions** is removed from every Phase 18 pretraining run (FC and VBN alike). It is chosen as a spread-out pattern, not a block. Trials at those positions are dropped from the training data store when it loads. No loss sees them, not even the SSL loss, which in Phase 17 also drew windows from labelled trials. Two test tasks come out of this:
- `gabor_seen54`: the 54 positions the model was trained on, the same kind of test as Phase 17.
- `gabor_new27`: the 27 positions it has **never** seen. Pretraining can only help here through general structure (retinotopy), not a memorised decoder.

**VBN image set H.** The H head is removed from pretraining, so the model is trained on image set G only. Test tasks are `vbn_img_G` (seen) and `vbn_img_H` (novel images). This is secondary; Phase 17 suggests images are near ceiling anyway.

**Methods for unseen classes.** There is no pretrained head for these classes, so:
- `readin_head`: fit the new mouse's read-in and a fresh head on k trials per class.
- `seen_then_new`: fit the read-in on the mouse's **seen-position** trials through the pretrained head, which uses labels cheap to collect, then fit only a fresh head on k trials of the new positions. This is the practical calibration story: calibrate a new implant on a standard stimulus, then decode new stimuli from a few examples.
- `pmlr`: the from-scratch baseline.

### 3. Train properly: the "deep training" changes

| Change | Why |
|---|---|
| **Fixed step count**, set from uncontended speed so the full budget is used | Phase 17 runs stopped at about 10.7 h of 23 h, because speed was measured under contention |
| **2 seeds of `main`**, reported as a mean ± spread, and as a 2-model ensemble | gives the run-to-run variance Phase 17 lacked; ensembles are a reliable cheap gain |
| **EMA of weights** (decay 0.999), evaluated instead of the raw weights | standard, low-risk generalisation gain for transformers |
| **Label smoothing 0.1** on the supervised and meta heads | 81-way Gabor heads are confidently wrong on neighbouring positions; smoothing calibrates them |
| Architecture unchanged (14.4M, width 384, 8 layers) | no time to tune it before Friday; data, not model size, was the proven lever (H2) |

**Not changed:** the objectives (supervised, SSL, meta). Phase 17's H3 showed they help.

### 4. Data scaling curve

Retrain on nested, seeded subsets of the pretraining mice: **25% and 50%**, with **the same step count** as `main` (compute-matched). Together with `main` (100%), this gives three points on a curve of accuracy against pretraining mice, on `gabor_seen54`, `gabor_new27` and images.

### Runs

| Run | Pretrain mice | Seed | Purpose |
|---|---|---|---|
| `main_s0` | 100% | 0 | headline |
| `main_s1` | 100% | 1 | seed variance; ensemble with s0 |
| `scale50` | 50% | 0 | scaling |
| `scale25` | 25% | 0 | scaling |

All runs hold out the 27 Gabor positions and image set H. There is no new `bo_only` or `sup_only`: those ablations are answered.

### Evaluation (same protocol as Phase 17, written into the rule before training)

- k ∈ {0, 1, 2, 5, 10, 20} trials per class; 5 seeds; time-ordered calibration/test split.
- Mouse is the unit of analysis; paired bootstrap CIs and Wilcoxon tests; ceiling = within-session CV.
- Regularisation is chosen on dev and frozen; locked is run once.
- **New metric for Gabor:** mean position error in screen degrees. "Wrong" answers that land on a neighbouring position count as near misses; this matters for an implant audience.
- Pre-registered hypotheses:
  - **H5:** on `gabor_new27`, `main` beats `pmlr` at low k. This is the generalisation claim.
  - **H6:** the effect of seed is smaller than the `main` − `pmlr` effect.
  - **H7:** accuracy rises with pretraining mice (25 → 50 → 100%).
  - **H8:** `seen_then_new` beats `readin_head` on `gabor_new27`.

## Compute and timeline

Each run needs about 20 GPU-hours on a P100 (Phase 17 `main` ran at about 2.2 steps/s uncontended), or about 6–8 hours on an A100. **Training all four in parallel needs 4 GPUs from Tuesday.**

What Hummingbird has:
- 1 P100 frees up Wednesday 06:55, at the latest.
- The other 3 are held until Saturday 09:39, after Friday.

| Option | What fits by Thursday evening |
|---|---|
| **Cloud GPUs** (for example 4× A100 for about 8 h; about $40–80, on your account) | everything above |
| Hummingbird only (1 P100 from Wednesday 07:00) | `main_s0` only, at about 60% length. No seeds, no scaling curve; the held-out-stimulus test still runs |

**Day by day (with 4 GPUs):**

| Day | Work |
|---|---|
| Mon night / Tue morning | rule, split, code changes, tests, smoke run |
| Tue | train all four runs |
| Wed | dev evaluation, then freeze |
| Thu | single locked evaluation; report and presentation figures |
| Fri | present |

## Honest risks

- **The `gabor_new27` result may be negative.** That is a real finding: it would mean the cross-mouse gain comes from transferring a learned decoder, not general visual structure. It would be reported as such.
- **The changes are not tested individually** (EMA, label smoothing, sampling). They are bundled into a single training change, with Phase 17 `main` as the reference on dev only. If dev shows the bundle hurts, the Phase 17 recipe is used for the locked runs; that decision is made on dev, before the freeze.
- **Evaluation is costly on CPU.** The Phase 17 dev grid took 4–6 h per session. On CPU, Phase 18 reuses the Phase 17 dev-chosen regularisation for unchanged methods and searches only the new ones.

## Amendment 2 (2026-12-02, after one dev session)

`seen_then_new` gets the mouse's trials at all 54 seen positions; `pmlr` does not. Two from-scratch controls now get the same trials: `scratch:seen_lda` and `scratch:seen_cov` (definitions in the rule). Their settings were fixed before they were run on any session, and both are always reported. The existing methods and hypotheses did not change.
