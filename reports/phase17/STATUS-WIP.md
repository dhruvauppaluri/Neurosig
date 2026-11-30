# Phase 17: work-in-progress status and design notes

Snapshot first taken 2026-11-28; updated 2026-11-30. **Still WIP:** training is done, the dev eval is done and frozen, and the locked eval is running. See `dev-results.md`.

## Where things stand

| Step | State |
|---|---|
| Rule, split, amendments 1 and 2 (`scale_rule.json`, `sets17.json`) | done, before any training |
| Fetch 167 FC and VBN sessions (`scripts/phase17/fetch17.py`) | done, 0 failures |
| Prep 199 sessions into the cache (`edge/phase17/prep17.py`) | done, 22 GB on the cluster (git-ignored) |
| Smoke run and eval code test on pretrain-only sessions | done, 3 eval bugs fixed |
| 23 h training: `main`, `bo_only`, `sup_only` (jobs 1030496–8) | done 2026-11-29: all three completed their full step counts |
| Dev eval (20 sessions), then freeze and mark | done 2026-11-30 (`dev-results.md`, `frozen17.json`) |
| Locked eval (38 sessions), run once | **running** (job 1037717) |
| `scale-results.md` | pending |

Sets (disjoint by mouse):

| Set | Mice | Sessions |
|---|---|---|
| Pretrain | 105 | 141 |
| Dev | 12 | 20 |
| Locked | 22 | 38 |

`locked_use.eval` in the rule is not set. The locked sessions have not been touched by any model.

Training logs sync to `reports/phase17/train/*.jsonl`. At about 1.9 h the step rates were higher than the rates measured at launch: main about 2.1 steps/s against 1.05 planned. So the fixed step totals may finish before the 23 h cap.

## Pipeline

1. `scripts/phase17/split17.py` writes the metadata-only split and rule.
2. `scripts/phase17/fetch17.py <fc|vbn> <session>` streams NWB from Allen S3 into `data/phase17/`.
3. `edge/phase17/prep17.py` builds the cache and vocabulary.
4. `scripts/phase17/train17.py <main|bo_only|sup_only>` trains a run.
5. `scripts/phase17/eval17.py run <session>` evaluates one session. After that come `freeze`, `mark` and `summarize`.
6. The cluster wrappers are in `jobs/`: `train17.sbatch`, `eval17.sbatch` with `LIST=jobs/eval17_dev.txt` or `jobs/eval17_locked.txt`, `fetch17.sbatch` and `prep17.sbatch`.

The model is `edge/phase17/model17.py`, a 14.4M shared-parameter transformer. It has a per-mouse read-in (D, b) fitted with everything else frozen. The tests are in `edge/tests/test_phase17.py`.

## Design discussion behind Phase 17

**Why not train on the whole dataset with a reward or penalty?**
- Supervised cross-entropy already is a right/wrong penalty, and it is denser than an RL reward. RL would add variance and give no extra signal.
- The real limits were a different stimulus protocol per dataset and a different set of neurons per mouse. Neither one is a training-signal problem.
- Using every mouse for training leaves no honest test. So data is scaled across *pretraining* mice, and dev and locked mice are held out.

**Can we copy the trial patterns to make synthetic data?**
- Yes, but only as augmentation (Poisson resampling, jitter, time warp, unit dropout) and as self-supervision on spontaneous activity.
- Synthetic trials can only repeat structure the generator already holds. Fresh decodable information comes from more real mice.
- Simulated "new mice" (subsets of units, with the read-in refitted from k shots) are used as a meta-training step, so the model practises calibration.

**How it scaled up:** 32 sessions grew to 199, taken from Visual Coding BO and FC plus Visual Behavior Neuropixels. It uses per-task heads, a 23 h budget per run, and two ablations: `bo_only` tests whether more data helps, and `sup_only` tests whether SSL and meta help.

The full plan is in `reports/phase16/decode-scale-plan.md`. Amendment 1 there replaced class-agnostic heads with per-task heads. The hypotheses H1–H4 and the eval protocol are in `scale_rule.json` → `eval`.
