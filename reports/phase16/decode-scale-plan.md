# Scaled cross-mouse decoder: scope (draft, not yet a rule)

**Goal.** Part B found that a shared model with a fitted per-mouse read-in wins on spatial frequency but loses badly on natural-image identity. Its pretraining was small: 23–24 mice and at most 3,000 trials each. This experiment asks three questions:
1. Does pretraining on every usable Allen Neuropixels recording fix that?
2. Does self-supervision help?
3. Does practising calibration on simulated new mice help?

The evaluation is always on fresh, real mice that are never opened before their single locked use.

## 1. Data: everything public that fits the pipeline

| source | sessions / mice | labelled stimuli | role |
|---|---|---|---|
| Visual Coding Neuropixels, Brain Observatory 1.1 (DANDI 000021) | 32 / 32, **all already cached** (`data/phase14`); about 12.6k labelled 250 ms trials each (SG 6000, NS 5950, DG 628) | SG, DG, NS-118, gabors, flashes | pretraining only. All 32 have been decoded in Phases 13–16, so none can be a fresh test mouse. |
| Visual Coding Neuropixels, Functional Connectivity | 26 / 26, never opened | DG 4-direction (75 repeats + contrast series), gabors, flashes, dot motion, natural movie *(verify in step 0)* | split: pretrain / dev / **locked** |
| Visual Behavior Neuropixels (DANDI 000713) | about 153 / about 81, never opened | change detection on 8 natural images per session (image sets G/H, thousands of flashes), passive replay, gabors, flashes *(verify in step 0)* | split by mouse: pretrain / dev / **locked** |
| unlabelled activity in all of the above | spontaneous blocks, natural movies, inter-stimulus gaps | none | self-supervised pretraining |

Expected volume: roughly 200 sessions. That is about 3M labelled 250 ms windows plus roughly 5–8M unlabelled windows.
- **Raw download:** roughly 0.5 TB. Scratch has 2.1 PB free.
- **Compact cache:** each session is reduced to a Phase 14-style npz (units, waveforms, 10 ms counts) of about 30–60 MB, and the raw NWB is deleted.
- **Network:** compute nodes have internet access (checked). Fetching is a 92-CPU array job that will take a few hours.

**Split.** It is drawn by seeded permutation and written into the rule *before any new session is opened*. It is by mouse: a VBN mouse's two sessions stay together.
- **Locked:** 6 FC mice and 16 VBN mice, used once.
- **Dev:** 4 FC mice and 8 VBN mice, used to choose adaptation hyperparameters.
- **Pretrain:** everything else, plus all 32 BO1.1 mice.

## 2. Model and training

**Model.**
- The Phase 16 read-in is upgraded to a POYO-style unit embedding. Each unit's embedding comes from its label-free features (area, layer, waveform, depth, firing rate) plus a learned per-unit vector.
- The time bins (10 ms, 25 per window) go into a transformer of about **15M parameters** (width 384, 8 layers). The B2 transformer had 1.23M.
- Decoding uses class-agnostic heads, a prototype or linear probe on the latent. A new mouse with a new image set (VBN sets G/H vs BO-118) can then be decoded without a head trained on those classes.

**Objectives,** mixed in each batch:
1. **Supervised:** the cross-entropy you asked about. This is the "penalty when it misunderstands."
2. **Self-supervised masking:** hide 30% of units or time bins and predict their spike counts with a Poisson loss. This lets the model use all unlabelled data.
3. **Simulated new mice (meta-learning):** take a pretraining mouse, keep a random 40–80% of its units, discard their learned vectors, fit a fresh read-in from k ∈ {1, 2, 5, 10} trials per class, then score on its other trials. The model is trained to be easy to calibrate.
4. **Augmentation:** spike-time jitter of ±1 bin, unit dropout, ±10% time warp and Poisson resampling.

**Throughput.** On a P100, the B2 transformer (1.23M) ran at about 7.5k windows/s. A 15M model should run at about 0.6–0.8k windows/s, which is about 55–70M windows per GPU-day. That is **about 7–10 epochs over all of the data in 24 h**. Data is the limit, not compute, so the run uses everything.

## 3. The 24 h run: 3 P100s in parallel, 1 kept spare

| GPU | run | question it answers |
|---|---|---|
| 1 | **main:** all data, all four objectives | best achievable |
| 2 | same model, **BO1.1 data only** | does more data help? |
| 3 | all data, **supervised + augmentation only** (no masking, no meta) | do self-supervision and meta-learning help? |

- **Checkpoints:** written every 30 min with atomic save and resume, as in Part B, and mirrored to the Mac.
- **Partition limits:** the Slurm limit on the GPU partition is unlimited, but I'll request 26 h with requeue.
- **CPU side,** running at the same time: baselines on the dev and locked mice.
  - per-mouse logistic regression
  - shrinkage LDA, the within-session ceiling
  - the Phase 16 shared GRU retrained on BO1.1, as the Part B reference

## 4. Evaluation on fresh mice (dev, then locked once)

**Calibration curve.** Same as Part B: k = 0, 1, 2, 5, 10, 20 trials per class, 5 seeds, a fixed time-ordered test half, and paired per-mouse confidence intervals.

**Tasks:**
- VBN 8-image identity, both on images seen in pretraining and on the other image set (unseen)
- FC drifting-grating direction
- gabor position and flashes as easy controls

**New arm: calibrate on a cheap generic stimulus.** Fit the new mouse's read-in on a short gabor or flash block, with no target-task labels, then decode images. If this works, the expensive per-mouse calibration on the target task goes away.

**Metrics:**
- accuracy vs k
- trials to reach 90% of the within-session ceiling
- INT8 drop, CPU latency and parameter count

## 5. Timeline (about 2 days of wall time)

| step | time |
|---|---|
| 0. Write the rule and split; check the FC/VBN inventory and stimulus tables (metadata only) | 1–2 h |
| 1. Fetch and cache about 194 sessions (CPU array) | 4–8 h |
| 2. Implement the model, objectives and meta loop; tests; a 30-minute smoke run on 1 GPU | about 4 h, overlapping step 1 |
| 3. **24 h training** (3 runs) | 24 h |
| 4. Dev adaptation sweep and freeze; locked eval; report | 3–4 h |

## 6. Risks and limits, stated up front

- **More data may not fix natural images.** The new mouse's unit-to-image mapping still has to come from its own trials. The generic-stimulus arm and the meta-learning ablation say how much of the gap is closable.
- **The test images differ from pretraining.** BO-118 and VBN G/H differ in protocol (passive vs active behaviour, image sets). Transfer across protocols can fail, and the reasons would be confounded.
- **One seed per 24 h run.** The ablations are single runs, so their differences carry no seed-variance estimate. They will be read alongside per-mouse paired effects.
- **Unverified stimulus details.** FC and VBN stimulus details above are from memory and are checked in step 0, before the rule is final.
- **Cluster contention.** The GPU node is shared. If only 2 P100s are free, run 3 (the objective ablation) is dropped first.
- **Repo paths.** This work is outside the Phase 16 Part B file scope. It needs its own phase directory (`scripts/phase17/`, `edge/phase17/`, `reports/phase17/`) and the parent session's agreement.
