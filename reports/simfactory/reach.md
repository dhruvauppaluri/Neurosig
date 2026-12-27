# Reach and paw motor sketch: 2-D tuning, preparatory ramp, and two evaluation fixes

**Status: assumption-based sketch. Not calibrated on mice. Not evidence about mice.** The monkey MC_Maze recording
was used only to check the order of magnitude of the structure, and no constant was fitted to a monkey number.

## What this is, in plain words

* Before: each reach-mode neuron had one scalar movement gain on speed and one on signed x-velocity. The hand's y
  velocity was never encoded, and nothing happened before movement.
* Now (`simfactory/motor.py`): each neuron has a 2-D hand-velocity preference (a preferred direction and a heavy-tailed
  gain), a preparatory preference (its own direction and gain, offset from the movement direction by an angle with a
  set mean cosine), and an untuned preparatory gain. The preparatory signal is a ramp that holds from target onset to
  movement onset and collapses at movement onset.
* Result, ibl_v1, reach, held-out seeds 6-10: the hand velocity is now decoded above its circular-shift null
  (decode minus null +0.30, from +0.06 before). With the movement gain set to 0 the decode is at the null
  (+0.005), which is the negative control. The fraction of units modulated in the preparatory epoch rises from 6%
  to 28% (MC_Maze: 32%, order-of-magnitude check only).
* Wheel and passive sessions are bit-identical to the pre-change record (per-array truth digests and trace digest).
* **Not met: the preparatory / movement tuning correlation.** The estimator gives 0.57-0.59 with real directions and
  0.53-0.56 with the directions shuffled across trials. So the number is not
  evidence of tuning. An independent check with a known answer showed that trial-to-trial gain shared by both epochs
  inflates it, and that shuffling directions does not measure that inflation. Tuning from disjoint trial halves is
  unbiased in that toy case, but on full simulated sessions it still gives about 0.2 with all motor tuning switched
  off, so it is not a repair either. The 0.59 versus 0.10 comparison in the original brief cannot be judged with this estimator. The generative
  correlation is 0.1 by construction (tested in `simfactory/tests/test_motor.py`). I did not change the estimator,
  because the brief asks for the same one. No estimator tried so far gives zero when there is no tuning.
* Paw "decodes below its null": the cause was in the **evaluation target**, not in the neural model. The paw's 2-D
  hand velocity included grooming, a 2 mm, 5-8 Hz y oscillation with a velocity SD of about 16 mm/s, against 0.4-1 mm/s
  without it. Neurons encode grooming only through the unsigned speed term, so the signed y target was unpredictable.
  Decoding the task hand velocity instead lifts paw from -0.19 to +0.64 (calibration) and -0.06 to +0.53 (held out).
  Attribution: keeping the pre-change spikes and changing only the target gives +0.19 and +0.16, so most of the paw
  gain comes from the new motor drive, and the target change removes the grooming penalty.
* Gain-0 controls are only a true null for reach. For paw and wheel the choice pathway (the wheel turn, and the paw
  reach toward the chosen side) is real signal that correlates with the hand's direction, so gain 0 is not a null
  there (paw +0.11, wheel +0.16 on held-out seeds). That is a property of these tasks, not of the new code.

## Defects found and fixed (both affect reach and/or paw only)

1. **Reach trials had `choice = side`.** A reach has no choice, but the choice drive ramped with the target side
   during movement, so neurons carried target direction even with no movement tuning. The gain-0 control was +0.06
   and is now +0.005. Fix: reach trials use `choice = 0` (none). Wheel and paw are unchanged.
2. **Paw evaluation target included grooming** (see above). Fix: the decoding target and the motor command in
   reach and paw are the task hand velocity without grooming. Grooming stays in the trajectory and in the unsigned
   speed series that neurons already respond to.

Movement gain is applied once, inside `motor_columns` (the neuron table), as the coordinator requested; `motor_drive`
multiplies nothing.

## Parameters (all ASSUMED; set before the calibration run and not re-tuned)

| constant | value | meaning |
|---|---|---|
| STRONG_FRACTION | 0.25 | share of strongly tuned units |
| MOVE_GAIN_STRONG / WEAK | [0.8, 0.3] / [0.15, 0.6] | (lognormal median, log SD) of movement tuning |
| PREP_GAIN_STRONG / WEAK | [0.6, 0.3] / [0.12, 0.6] | (lognormal median, log SD) of preparatory tuning |
| PREP_UNTUNED_LAPLACE_SCALE | 0.3 | Laplace scale of the untuned preparatory gain (signed, heavy-tailed) |
| PREP_MOVE_CORR | 0.1 | target mean cosine between preparatory and movement preferred directions |
| PREP_MOVE_JITTER_RAD | 0.3 | per-unit spread of that angle |
| PREP_RAMP_S | 0.2 | ramp time to the hold level |

Why heavy-tailed gains: a Gaussian with the same mean has too many units with the wrong sign and too few strong ones.
This is an assumption, not a measurement.

## Controls, held-out and calibration

Tables below are generated from `reach_rows_after.json` and `reach_rows_before.json`. "Shuffled" is the estimator's own
null for the tuning correlation: directions permuted across trials, five times, averaged. "Decode minus null" is the
decoded R2 minus the circular-shift null median. Units: 60 matched units, 240 s, bin 0.05 s, five subsamples per seed.

## Honest caveats

* Calibration seeds 1-5 were used to diagnose the two defects above. Held-out seeds 6-10 were run once after the
  last code change and not used for any decision. Their baseline numbers were computed before any edit, with the
  same estimator, and were not used to choose anything.
* Circularity: the constants were set before running and were not tuned. The MC_Maze numbers (decode +0.44 over null,
  preparatory fraction 0.32, movement fraction 0.61, tuning correlation 0.095) were used for order-of-magnitude
  checking only. The tuning-correlation comparison is not valid with this estimator (see above).
* Priors: ibl_v1 only, as instructed. The placeholder rows in `reach_rows_before.json` are pre-change only.
  `ibl_v2` is not evaluated.
* Not verified: the mapping from these sketch parameters to real mouse reaching. Nothing here is a mouse claim.

## Commands

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
# pre-change baseline (run before the edits; cannot be re-run now):
.venv/bin/python -m simfactory.calibrate.nlb motor --seeds 1,2,3,4,5,6,7,8,9,10 --raw-rows reports/simfactory/reach_rows_before.json
# after (ibl_v1):
.venv/bin/python -m simfactory.calibrate.nlb motor --seeds 1,2,3,4,5,6,7,8,9,10 --priors ibl_v1 --raw-rows reports/simfactory/reach_rows_after.json
# paw attribution: pre-change spikes (motor columns removed) with the new task-velocity target:
#   import simfactory.population as pop; pop.motor_columns = lambda *a, **k: {}
#   rows = nlb.motor_evaluation((1,...,10), modes=("paw",), priors=("ibl_v1",), gains=(1.0,))
# report:
.venv/bin/python -m simfactory.calibrate.nlb motor-report --after reports/simfactory/reach_rows_after.json --before reports/simfactory/reach_rows_before.json --attrib reports/simfactory/reach_rows_paw_task_target_on_prior_spikes.json
# tests:
.venv/bin/python -m unittest simfactory.tests.test_motor
```

Seeds: the simulator seeds are 1-10 (`SeedTree(seed)`), and the subsample draws use `1000*draw + seed`.

<!-- BEGIN GENERATED TABLES -->

### Mean ± SD over seeds (each seed is the mean of 5 subsamples of 60 units, 240 s)

| priors | mode | movement_gain | decode R2 | shift-null R2 (median) | decode minus null | p | peak gain | prep frac | move frac | prep-move r | prep-move r, direction-shuffled | best lag (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ibl_v1 | ibl_wheel | 1 | 0.090 ± 0.250 | -0.202 ± 0.023 | 0.292 ± 0.270 | 0.102 | 0.354 ± 0.189 | n/a ± n/a | 0.427 ± 0.140 | n/a ± n/a | n/a ± n/a | -0.054 ± 0.101 |
| ibl_v1 | ibl_wheel | 0 | 0.025 ± 0.187 | -0.192 ± 0.014 | 0.218 ± 0.195 | 0.060 | 0.227 ± 0.149 | n/a ± n/a | 0.017 ± 0.035 | n/a ± n/a | n/a ± n/a | -0.117 ± 0.081 |
| ibl_v1 | paw | 1 | 0.355 ± 0.114 | -0.228 ± 0.097 | 0.584 ± 0.139 | 0.048 | 0.543 ± 0.116 | n/a ± n/a | 0.305 ± 0.103 | n/a ± n/a | n/a ± n/a | 0.038 ± 0.014 |
| ibl_v1 | paw | 0 | -0.027 ± 0.137 | -0.175 ± 0.009 | 0.149 ± 0.144 | 0.104 | 0.198 ± 0.113 | n/a ± n/a | 0.019 ± 0.040 | n/a ± n/a | n/a ± n/a | -0.146 ± 0.022 |
| ibl_v1 | reach | 1 | 0.187 ± 0.130 | -0.177 ± 0.008 | 0.364 ± 0.135 | 0.048 | 0.393 ± 0.111 | 0.276 ± 0.058 | 0.411 ± 0.149 | 0.582 ± 0.100 | 0.548 ± 0.079 | 0.049 ± 0.017 |
| ibl_v1 | reach | 0 | -0.167 ± 0.011 | -0.174 ± 0.006 | 0.006 ± 0.009 | 0.415 | 0.116 ± 0.006 | 0.072 ± 0.064 | 0.016 ± 0.022 | 0.695 ± 0.111 | 0.604 ± 0.090 | 0.051 ± 0.181 |

### Before and after, by seed set (priors ibl_v1; mean over seeds in the set)

| mode | movement_gain | seeds | decode minus null: before | after | prep frac: before | after | prep-move r: before | after | prep-move r, shuffled (after) | peak gain: before | after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reach | 1 | calibration 1-5 | +0.071 | +0.425 | +0.065 | +0.277 | +0.589 | +0.570 | +0.533 | +0.253 | +0.444 |
| reach | 0 | calibration 1-5 | +0.062 | +0.008 | +0.081 | +0.079 | +0.639 | +0.686 | +0.605 | +0.164 | +0.119 |
| paw | 1 | calibration 1-5 | -0.185 | +0.636 | n/a | n/a | n/a | n/a | n/a | +0.394 | +0.582 |
| paw | 0 | calibration 1-5 | +0.056 | +0.189 | n/a | n/a | n/a | n/a | n/a | +0.132 | +0.228 |
| ibl_wheel | 1 | calibration 1-5 | +0.392 | +0.392 | n/a | n/a | n/a | n/a | n/a | +0.424 | +0.424 |
| ibl_wheel | 0 | calibration 1-5 | +0.280 | +0.280 | n/a | n/a | n/a | n/a | n/a | +0.274 | +0.274 |
| reach | 1 | held out 6-10 | +0.055 | +0.303 | +0.059 | +0.275 | +0.644 | +0.594 | +0.562 | +0.195 | +0.343 |
| reach | 0 | held out 6-10 | +0.039 | +0.005 | +0.067 | +0.064 | +0.690 | +0.704 | +0.603 | +0.136 | +0.112 |
| paw | 1 | held out 6-10 | -0.057 | +0.531 | n/a | n/a | n/a | n/a | n/a | +0.313 | +0.504 |
| paw | 0 | held out 6-10 | +0.043 | +0.108 | n/a | n/a | n/a | n/a | n/a | +0.119 | +0.168 |
| ibl_wheel | 1 | held out 6-10 | +0.192 | +0.192 | n/a | n/a | n/a | n/a | n/a | +0.285 | +0.285 |
| ibl_wheel | 0 | held out 6-10 | +0.155 | +0.155 | n/a | n/a | n/a | n/a | n/a | +0.179 | +0.179 |

### Paw attribution (priors ibl_v1, gain 1; mean over seeds)

| seeds | pre-edit spikes, grooming in target (before) | pre-edit spikes, task target | motor drive, task target (after) |
|---|---|---|---|
| calibration 1-5 | -0.185 | +0.194 | +0.636 |
| held out 6-10 | -0.057 | +0.161 | +0.531 |

### Per seed (mean over draws)

| priors | mode | gain | seed | decode R2 | null median | decode minus null | prep frac | move frac | prep-move r |
|---|---|---|---|---|---|---|---|---|---|
| ibl_v1 | reach | 1 | 1 | 0.152 | -0.184 | 0.336 | 0.243 | 0.407 | 0.708 |
| ibl_v1 | reach | 1 | 2 | 0.228 | -0.171 | 0.399 | 0.270 | 0.493 | 0.684 |
| ibl_v1 | reach | 1 | 3 | 0.411 | -0.196 | 0.607 | 0.303 | 0.657 | 0.545 |
| ibl_v1 | reach | 1 | 4 | 0.395 | -0.180 | 0.575 | 0.327 | 0.533 | 0.500 |
| ibl_v1 | reach | 1 | 5 | 0.034 | -0.172 | 0.206 | 0.243 | 0.223 | 0.411 |
| ibl_v1 | reach | 1 | 6 | 0.187 | -0.171 | 0.358 | 0.353 | 0.463 | 0.591 |
| ibl_v1 | reach | 1 | 7 | 0.106 | -0.170 | 0.277 | 0.223 | 0.280 | 0.567 |
| ibl_v1 | reach | 1 | 8 | 0.198 | -0.176 | 0.375 | 0.353 | 0.540 | 0.671 |
| ibl_v1 | reach | 1 | 9 | 0.114 | -0.173 | 0.286 | 0.267 | 0.253 | 0.668 |
| ibl_v1 | reach | 1 | 10 | 0.046 | -0.175 | 0.221 | 0.177 | 0.263 | 0.474 |
| ibl_v1 | reach | 0 | 1 | -0.185 | -0.181 | -0.004 | 0.043 | 0.010 | 0.742 |
| ibl_v1 | reach | 0 | 2 | -0.165 | -0.167 | 0.002 | 0.083 | 0.023 | 0.769 |
| ibl_v1 | reach | 0 | 3 | -0.173 | -0.185 | 0.012 | 0.147 | 0.040 | 0.813 |
| ibl_v1 | reach | 0 | 4 | -0.151 | -0.176 | 0.026 | 0.123 | 0.023 | 0.667 |
| ibl_v1 | reach | 0 | 5 | -0.171 | -0.174 | 0.003 | 0.000 | 0.000 | 0.441 |
| ibl_v1 | reach | 0 | 6 | -0.156 | -0.167 | 0.011 | 0.123 | 0.000 | 0.628 |
| ibl_v1 | reach | 0 | 7 | -0.156 | -0.170 | 0.014 | 0.037 | 0.000 | 0.694 |
| ibl_v1 | reach | 0 | 8 | -0.169 | -0.173 | 0.004 | 0.160 | 0.063 | 0.832 |
| ibl_v1 | reach | 0 | 9 | -0.179 | -0.173 | -0.006 | 0.000 | 0.000 | 0.668 |
| ibl_v1 | reach | 0 | 10 | -0.169 | -0.170 | 0.001 | 0.000 | 0.000 | 0.697 |
| ibl_v1 | paw | 1 | 1 | 0.329 | -0.208 | 0.538 | n/a | 0.227 | n/a |
| ibl_v1 | paw | 1 | 2 | 0.365 | -0.194 | 0.559 | n/a | 0.407 | n/a |
| ibl_v1 | paw | 1 | 3 | 0.319 | -0.495 | 0.815 | n/a | 0.410 | n/a |
| ibl_v1 | paw | 1 | 4 | 0.592 | -0.195 | 0.787 | n/a | 0.380 | n/a |
| ibl_v1 | paw | 1 | 5 | 0.298 | -0.182 | 0.480 | n/a | 0.160 | n/a |
| ibl_v1 | paw | 1 | 6 | 0.295 | -0.257 | 0.551 | n/a | 0.350 | n/a |
| ibl_v1 | paw | 1 | 7 | 0.215 | -0.185 | 0.400 | n/a | 0.130 | n/a |
| ibl_v1 | paw | 1 | 8 | 0.489 | -0.202 | 0.690 | n/a | 0.373 | n/a |
| ibl_v1 | paw | 1 | 9 | 0.403 | -0.173 | 0.576 | n/a | 0.353 | n/a |
| ibl_v1 | paw | 1 | 10 | 0.248 | -0.192 | 0.440 | n/a | 0.260 | n/a |
| ibl_v1 | paw | 0 | 1 | -0.063 | -0.188 | 0.125 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 2 | 0.020 | -0.176 | 0.196 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 3 | 0.301 | -0.193 | 0.494 | n/a | 0.103 | n/a |
| ibl_v1 | paw | 0 | 4 | -0.074 | -0.169 | 0.095 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 5 | -0.134 | -0.168 | 0.034 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 6 | 0.006 | -0.170 | 0.176 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 7 | -0.118 | -0.168 | 0.050 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 8 | 0.070 | -0.180 | 0.250 | n/a | 0.083 | n/a |
| ibl_v1 | paw | 0 | 9 | -0.146 | -0.168 | 0.022 | n/a | 0.000 | n/a |
| ibl_v1 | paw | 0 | 10 | -0.131 | -0.175 | 0.044 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 1 | 1 | 0.205 | -0.221 | 0.426 | n/a | 0.423 | n/a |
| ibl_v1 | ibl_wheel | 1 | 2 | 0.136 | -0.186 | 0.322 | n/a | 0.517 | n/a |
| ibl_v1 | ibl_wheel | 1 | 3 | 0.669 | -0.261 | 0.930 | n/a | 0.693 | n/a |
| ibl_v1 | ibl_wheel | 1 | 4 | 0.045 | -0.196 | 0.241 | n/a | 0.563 | n/a |
| ibl_v1 | ibl_wheel | 1 | 5 | -0.155 | -0.196 | 0.041 | n/a | 0.273 | n/a |
| ibl_v1 | ibl_wheel | 1 | 6 | 0.240 | -0.190 | 0.430 | n/a | 0.437 | n/a |
| ibl_v1 | ibl_wheel | 1 | 7 | -0.117 | -0.196 | 0.079 | n/a | 0.273 | n/a |
| ibl_v1 | ibl_wheel | 1 | 8 | 0.110 | -0.197 | 0.306 | n/a | 0.470 | n/a |
| ibl_v1 | ibl_wheel | 1 | 9 | -0.122 | -0.186 | 0.063 | n/a | 0.350 | n/a |
| ibl_v1 | ibl_wheel | 1 | 10 | -0.108 | -0.188 | 0.080 | n/a | 0.270 | n/a |
| ibl_v1 | ibl_wheel | 0 | 1 | -0.007 | -0.214 | 0.207 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 0 | 2 | 0.104 | -0.182 | 0.286 | n/a | 0.007 | n/a |
| ibl_v1 | ibl_wheel | 0 | 3 | 0.484 | -0.219 | 0.702 | n/a | 0.087 | n/a |
| ibl_v1 | ibl_wheel | 0 | 4 | -0.056 | -0.193 | 0.137 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 0 | 5 | -0.127 | -0.193 | 0.066 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 0 | 6 | 0.075 | -0.181 | 0.255 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 0 | 7 | -0.124 | -0.180 | 0.057 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 0 | 8 | 0.116 | -0.190 | 0.306 | n/a | 0.080 | n/a |
| ibl_v1 | ibl_wheel | 0 | 9 | -0.082 | -0.184 | 0.101 | n/a | 0.000 | n/a |
| ibl_v1 | ibl_wheel | 0 | 10 | -0.130 | -0.188 | 0.058 | n/a | 0.000 | n/a |

<!-- END GENERATED TABLES -->