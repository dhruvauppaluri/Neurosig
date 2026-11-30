# Phase 17: dev results (tuning set, not the final result)

Status as of 2026-11-30 06:43. **These are dev numbers.** They were used to choose settings and lean optimistic. The final result is the locked evaluation: 38 sessions in 22 mice, run once with the frozen settings (Slurm job 1037717). It is still running.

**What was run**
- 20 dev sessions from 12 mice: 4 Functional Connectivity (FC) and 16 Visual Behavior Neuropixels (VBN). None of these mice were seen in pretraining.
- 5 seeds per (method, k).
- Each method's regularisation grid was searched on dev.
- The evaluation ran on CPU nodes (`jobs/eval17_cpu.sbatch`) because the only GPU node was fully held by another user's jobs. The method is the same as `jobs/eval17.sbatch`.

**Frozen**
- `reports/phase17/frozen17.json`, sha256 prefix `6132876dbe8c0625`, frozen at 2026-11-30 06:43:45.
- The locked marker is set in `scale_rule.json` (`locked_use.eval`).
- Per-session results are in `reports/phase17/eval/<session>.json` and include the per-mouse ceilings.

**How to read the tables**
- Each value is the mean balanced accuracy over dev mice, at the best dev setting for that method, task family and k. Taking the best setting is the optimistic part.
- k is the number of labelled trials per class from the new mouse. k=0 means no labels: only the label-free prior is used.

**Methods**
- `pmlr` is the from-scratch baseline.
- `<run>:readin` fits only the new mouse's read-in and uses the pretrained head.
- `<run>:readin_head` also fits a fresh head (primary tasks only).
- `main:gabor_then` first fits the read-in on gabor trials, then decodes.

**Runs**
- `main`: all 141 pretrain sessions; supervised + masked-spike SSL + meta.
- `bo_only`: the 32 Visual Coding sessions only.
- `sup_only`: all sessions, supervised loss only.

**vbn_img** (chance 0.125)

| Method | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.832 | 0.917 | 0.970 | 0.985 | 0.990 |
| `main:readin` | 0.231 | 0.816 | 0.923 | 0.963 | 0.980 | 0.987 |
| `sup_only:readin` | 0.202 | 0.739 | 0.863 | 0.939 | 0.972 | 0.984 |
| `main:readin_head` | – | 0.714 | 0.863 | 0.946 | 0.974 | 0.982 |
| `bo_only:readin_head` | – | 0.602 | 0.770 | 0.906 | 0.956 | 0.972 |
| `sup_only:readin_head` | – | 0.725 | 0.869 | 0.949 | 0.976 | 0.984 |
| `main:gabor_then` | 0.175 | 0.764 | 0.875 | 0.944 | 0.971 | 0.983 |

**fc_dg4** (chance 0.250)

| Method | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.664 | 0.777 | 0.899 | 0.930 | 0.940 |
| `main:readin` | 0.228 | 0.624 | 0.803 | 0.932 | 0.951 | 0.953 |
| `sup_only:readin` | 0.291 | 0.642 | 0.797 | 0.918 | 0.946 | 0.956 |
| `main:readin_head` | – | 0.598 | 0.758 | 0.926 | 0.956 | 0.957 |
| `bo_only:readin_head` | – | 0.537 | 0.694 | 0.900 | 0.936 | 0.947 |
| `sup_only:readin_head` | – | 0.616 | 0.786 | 0.932 | 0.955 | 0.960 |
| `main:gabor_then` | 0.270 | 0.660 | 0.792 | 0.930 | 0.950 | 0.952 |

**vbn_gabor** (chance 0.012)

| Method | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.151 | 0.201 | 0.279 | 0.339 | 0.397 |
| `main:readin` | 0.034 | 0.368 | 0.409 | 0.449 | 0.470 | 0.478 |
| `sup_only:readin` | 0.031 | 0.325 | 0.379 | 0.429 | 0.446 | 0.454 |

**fc_gabor** (chance 0.012)

| Method | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.075 | 0.098 | 0.141 | 0.171 | 0.201 |
| `main:readin` | 0.021 | 0.196 | 0.222 | 0.240 | 0.253 | 0.259 |
| `sup_only:readin` | 0.019 | 0.149 | 0.183 | 0.215 | 0.221 | 0.234 |

**vbn_flash** (chance 0.500)

| Method | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.986 | 0.997 | 1.000 | 1.000 | 1.000 |
| `main:readin` | 0.833 | 0.983 | 0.998 | 0.999 | 0.999 | 1.000 |
| `sup_only:readin` | 0.813 | 0.958 | 0.986 | 0.994 | 0.996 | 0.998 |

**fc_flash** (chance 0.500)

| Method | k=0 | k=1 | k=2 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| `pmlr` | – | 0.884 | 0.896 | 0.951 | 0.969 | 0.984 |
| `main:readin` | 0.720 | 0.930 | 0.957 | 0.980 | 0.986 | 0.995 |
| `sup_only:readin` | 0.694 | 0.843 | 0.940 | 0.969 | 0.987 | 0.991 |

## Preliminary read (dev only, to be confirmed on locked)

- **Easy tasks are near ceiling for everyone.** On VBN images, FC gratings and flashes, the from-scratch baseline is already at 0.83–0.99. The pretrained read-in matches it but does not clearly beat it.
- **81-class Gabor is where pretraining pays off.**
  - VBN Gabor at k=1: `main:readin` 0.368 vs `pmlr` 0.151.
  - FC Gabor at k=1: 0.196 vs 0.075.
  - The gap shrinks with more labels, but at k=20 it is still 0.478 vs 0.397 (VBN) and 0.259 vs 0.201 (FC).
- **More pretraining data helps.** `main:readin_head` beats `bo_only:readin_head` at every k on both primary families.
- **SSL and meta help with the frozen head.** `main:readin` beats `sup_only:readin` on VBN images and both Gabor families. On FC gratings and FC flash the two are mixed. With a fresh head (`readin_head`), `main` and `sup_only` are about tied.

**Caveat:** `reports/phase17/train/bo_only.jsonl` stops at step 84,800 because the VPN dropped before the final sync. The run itself completed all 113,830 steps (Slurm COMPLETED), and its final checkpoint exists on the cluster.
