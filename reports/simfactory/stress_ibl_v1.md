# Stress test: frozen detector, localizers and decoder (simulator-dependent)

> Kept for reference: this is the sweep on `ibl_v1`. The current sweep is `stress_ibl_v2.md`. The merge advice below did not hold on real recordings (`real_merge.md`).

**Simulator-dependent.** Every number is accuracy against simulator ground truth of the Brain Factory (`simfactory`, version 0.1.0). It is not a claim about real animals or about any human brain.
**Priors status: `ibl_v1` = ibl-calibrated.** The calibrated priors were fitted on the calibration split only.
**Frozen algorithms:** detector `real_v2` (detector-v2.0, 200-4500 Hz, median CAR, 4 sigma, global 0.5 ms merge); localizers `amplitude`, `weighted_scan` and the `peak_channel_position` baseline (`edge.localize`); decoder `simfactory.evaluate.decode_report`. No algorithm was tuned.
**Seeds:** 11, 12, 13, 14 (identical across conditions; comparisons are paired). **Baseline:** np1_32, 6 s, priors `ibl_v1`. **Decoder:** 120 s sessions.
**Code digest:** `3c55311a04933f9f` (sha256 of the evaluation sources; the cache is keyed by it). **Runs:** 440 cached, 0 missing. **Runtime:** sum of per-run compute 33.3 min (3 workers); wall clock 12.7 min in the last sweep invocation.

**Commands:**
```sh
.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1
.venv/bin/python -m simfactory.stress.report --priors ibl_v1
```

**Reduced for time (all 4 seeds kept):** decoder sessions 120 s (was 240 s); removed levels: noise 0.5, noise_shared 0.6, drift_speed +-3, gain 0.1, offset 50, movement 0.5, adc_bits 8, dead 0.05, noisy 0.05, hash 0.5, rate 0.5, shared_gain 0.5 and 2. No factor was dropped. **Runtime:** sum of per-run compute 33.3 min (3 workers); wall clock 12.7 min in the last sweep invocation.

## Reading

* **Signal to noise decides detection.** Halving spike amplitude takes F1 from 0.73 to 0.38; doubling it gives 0.84.
* **The probe-wide 0.5 ms merge is the detector's main avoidable loss.** 87% of missed spikes with SNR of 7 or more had another detection inside the merge window. With four times the density and four times the rate, merging only within 100 um raises recall at SNR 7 from 0.55 to 0.67 and F1 from 0.42 to 0.52. At normal load the gain is about 0.02. This is an experiment, the frozen detector is unchanged, and real recordings have to confirm it.
* **Noisy sites hurt localization more than dead ones.** Median axial error is 12 um at baseline, 23 um with 20% noisy sites and 12 um with 20% dead sites.
* **A 6-bit range breaks detection** (F1 0.53); 12 bits gain nothing over 10. A coarser step up to 16 uV barely matters (F1 0.73).
* **Drift is session-dependent.** Changing the drift RMS from the prior value to 60 um moves F1 by -0.04 to +0.02 depending on the seed. Four seeds are too few to call that nothing; docs/brain-factory.md lists six more, two of which lose 0.09. Tracking units through drift is not tested.
* **No measurable effect in these short sessions:** common-mode noise up to 40 uV (the common reference removes it), gain spread, offsets.
* **Unresolved background units have no effect here, and that is weak evidence.** Their number, rate and 15 uV amplitude are placeholders, and with the short measured footprints they stay below the noise.
* **Choice and stimulus side are not decodable** from 32 channels in 120 s: accuracy stays near the shuffle. Movement speed is, until shared fluctuations are four times larger or movement gain is large enough for a few extreme counts to break the linear fit.

## What the simulator does not contain

- Only the 30 kHz np1_32 probe geometry is exercised in the sweep (np1_384 and linear32 are not swept).
- Neurons are 25 to about 130 units in a 6 s session; no whole-brain or human population.
- Waveforms are parametric templates; no real spike shapes, no multi-electrode sorting artefacts beyond the model.
- Behaviour is the simulator's task model; decoding uses ground-truth spike ids, not sorted spikes.
- Noise is Gaussian and spatially correlated by an exponential kernel; no 1/f and no pickup beyond artifacts.
- Drift is a common OU process plus a linear depth gradient and a ramp; no tissue deformation or electrode-specific drift.
- Artifacts are common-mode pulses; no per-channel saturation events beyond the ADC clip.
- The localizer and detector see only the trace; neuron identity and sorting are ground truth, not estimated.
- Accuracy against simulator ground truth only; nothing here is measured on real recordings.

## Breaking points

First level where the paired drop from baseline breaks the rule in at least 3 of 4 seeds. Ordinal factors are searched outward from the baseline; categorical factors in list order. Rules: F1 drop > 0.10; median axial error > 1.5 x baseline (same seed); decoder speed R^2 drop > 50%.

| subsystem | factor | first breaking level | direction | seeds meeting |
|---|---|---|---|---|
| detector:real_v2 | density | 0.25 | below baseline | 4/4 |
| detector:real_v2 | snr | 0.5 | below baseline | 4/4 |
| localizer:amplitude | snr | 0.25 | below baseline | 4/4 |
| localizer:weighted_scan | snr | 0.25 | below baseline | 4/4 |
| detector:real_v2 | noise | 2 | above baseline | 4/4 |
| localizer:amplitude | noise | 4 | above baseline | 4/4 |
| localizer:weighted_scan | noise | 4 | above baseline | 4/4 |
| localizer:amplitude | noisy | 0.2 | above baseline | 4/4 |
| localizer:weighted_scan | noisy | 0.2 | above baseline | 3/4 |
| detector:real_v2 | adc_bits | 6 | below baseline | 3/4 |
| decoder:movement_speed:true | shared_gain | 4 | above baseline | 4/4 |
| decoder:movement_speed:true | movement | 0 | below baseline | 4/4 |
| decoder:movement_speed:degraded | shared_gain | 4 | above baseline | 4/4 |
| decoder:movement_speed:degraded | movement | 0 | below baseline | 4/4 |

Tested without reaching a breaking point:

- decoder:movement_speed:degraded: density, rate
- decoder:movement_speed:true: density, rate
- detector:real_v2: rate, similarity, noise_shared, decay, common_noise, drift, drift_speed, dead, noisy, gain, offset, hash, composition, movement, adc_lsb
- localizer:amplitude: density, rate, similarity, noise_shared, decay, common_noise, drift, drift_speed, dead, gain, offset, hash, composition, movement, adc_lsb, adc_bits
- localizer:weighted_scan: density, rate, similarity, noise_shared, decay, common_noise, drift, drift_speed, dead, gain, offset, hash, composition, movement, adc_lsb, adc_bits

### Smallest change that addresses each breaking point

Hypotheses unless the line says tested.

- **detector:real_v2**, density = 0.25: not a detector failure. The false-positive rate per channel stays the same while there are fewer true spikes, so precision and F1 fall. Recall does not. Report false positives per second for sparse populations.
- **detector:real_v2**, snr = 0.5: a matched-filter score before the threshold; in hardware, lower front-end noise. The threshold is relative to noise, so false positives stay constant and recall is what falls.
- **localizer:amplitude**, snr = 0.25: average several events of one unit before localizing, or require a higher detection score.
- **localizer:weighted_scan**, snr = 0.25: average several events of one unit before localizing, or require a higher detection score.
- **detector:real_v2**, noise = 2: a matched-filter score before the threshold; in hardware, lower front-end noise. The threshold is relative to noise, so false positives stay constant and recall is what falls.
- **localizer:amplitude**, noise = 4: average several events of one unit before localizing, or require a higher detection score.
- **localizer:weighted_scan**, noise = 4: average several events of one unit before localizing, or require a higher detection score.
- **localizer:amplitude**, noisy = 0.2: drop or down-weight noisy sites before fitting; the bad sites are easy to identify from their noise SD.
- **localizer:weighted_scan**, noisy = 0.2: drop or down-weight noisy sites before fitting; the bad sites are easy to identify from their noise SD.
- **detector:real_v2**, adc_bits = 6: keep at least 10 bits at a 2.34 uV step. At fixed step, fewer bits mean a smaller range: common-mode noise, offsets and large spikes clip.
- **decoder:movement_speed:true**, shared_gain = 4: remove slow shared fluctuations (for example the first principal component over seconds) before the ridge.
- **decoder:movement_speed:true**, movement = 0: not a failure. With movement tuning removed there is nothing to decode; this is the negative control.
- **decoder:movement_speed:degraded**, shared_gain = 4: remove slow shared fluctuations (for example the first principal component over seconds) before the ridge.
- **decoder:movement_speed:degraded**, movement = 0: not a failure. With movement tuning removed there is nothing to decode; this is the negative control.

## Per-condition results (median [min-max] over 4 seeds)

### density

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.511 [0.3-0.642] | 0.405 [0.215-0.494] | 0.714 [0.493-0.971] | 0.986 [0.97-1] | 0.995 [0.988-1] | 0.0116 [0-0.0196] | 11 [8.75-15] | 8 [6.45-13.4] | 126 [118-158] | 3.34 [2.83-4.63] |
| 0.5 | 0.701 [0.469-0.757] | 0.62 [0.406-0.772] | 0.75 [0.555-0.935] | 0.957 [0.914-0.968] | 0.986 [0.958-1] | 0.0302 [0.0199-0.0436] | 10.2 [9.35-12.1] | 7.74 [7-9.72] | 136 [129-143] | 3.98 [3.48-4.5] |
| 1 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 2 | 0.726 [0.665-0.815] | 0.902 [0.816-0.965] | 0.631 [0.508-0.767] | 0.854 [0.766-0.897] | 0.911 [0.879-0.97] | 0.167 [0.0931-0.248] | 11.3 [9.32-13.8] | 9.68 [7.12-10.2] | 136 [133-141] | 5.26 [4.52-6.47] |
| 4 | 0.643 [0.562-0.78] | 0.962 [0.902-0.988] | 0.497 [0.394-0.663] | 0.731 [0.624-0.86] | 0.817 [0.752-0.949] | 0.328 [0.146-0.474] | 11.4 [9.48-15] | 10.6 [6.93-12.5] | 142 [131-176] | 4.99 [4.66-6.08] |

### rate

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.606 [0.511-0.654] | 0.487 [0.379-0.645] | 0.78 [0.643-0.925] | 0.96 [0.938-0.976] | 0.996 [0.986-1] | 0.0162 [0.00985-0.0596] | 10.4 [9.28-14.6] | 9.3 [7.41-10.3] | 130 [122-145] | 4.95 [3.49-7.12] |
| 1 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 2 | 0.732 [0.615-0.836] | 0.912 [0.85-0.965] | 0.623 [0.451-0.79] | 0.858 [0.783-0.902] | 0.943 [0.891-0.985] | 0.109 [0.0934-0.269] | 10.6 [10-13.9] | 9.13 [7.91-10.2] | 119 [94.5-137] | 5.3 [4.67-6.25] |
| 4 | 0.669 [0.516-0.803] | 0.966 [0.922-0.987] | 0.52 [0.349-0.692] | 0.779 [0.681-0.827] | 0.879 [0.825-0.948] | 0.196 [0.167-0.43] | 12.1 [10.2-14.7] | 9.65 [8.27-12] | 138 [126-175] | 4.76 [3.71-5.91] |

### similarity

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 0.5 | 0.742 [0.695-0.823] | 0.821 [0.727-0.918] | 0.7 [0.558-0.871] | 0.92 [0.866-0.935] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 10.9 [9.3-12.8] | 8.77 [7.64-8.98] | 131 [119-146] | 6.13 [5.64-6.45] |
| 1 | 0.744 [0.701-0.824] | 0.825 [0.732-0.926] | 0.698 [0.564-0.874] | 0.922 [0.867-0.938] | 0.972 [0.937-0.978] | 0.0573 [0.0371-0.152] | 11.1 [9.83-12.2] | 8.98 [8.4-9.66] | 126 [108-132] | 5.45 [4.67-6.85] |

### snr

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.101 [0.063-0.14] | 0.26 [0.121-0.449] | 0.059 [0.0426-0.0975] | 1 [1-1] | n/a | 0.0573 [0.0371-0.152] | 25.7 [15.9-38] | 20.5 [14.1-38.8] | 125 [93.8-140] | 2.52 [2.13-3.78] |
| 0.5 | 0.375 [0.304-0.469] | 0.635 [0.439-0.775] | 0.258 [0.226-0.391] | 0.922 [0.819-0.969] | 1 [0.953-1] | 0.0573 [0.0371-0.152] | 13.6 [11.1-17.5] | 10.6 [8.94-13.2] | 135 [99.7-137] | 5.4 [4.15-6.56] |
| 1 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 2 | 0.843 [0.842-0.859] | 0.809 [0.773-0.926] | 0.901 [0.773-0.924] | 0.907 [0.823-0.926] | 0.925 [0.859-0.934] | 0.0573 [0.0371-0.152] | 8.51 [8.18-12.5] | 7.63 [6.27-7.9] | 132 [121-145] | 5.46 [4.54-6.21] |

### noise

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 2 | 0.377 [0.312-0.475] | 0.639 [0.453-0.78] | 0.26 [0.228-0.396] | 0.924 [0.819-0.969] | 1 [0.953-1] | 0.0573 [0.0371-0.152] | 13.9 [11.2-20.6] | 10.7 [9.45-14.2] | 132 [118-139] | 5.57 [3.38-6.47] |
| 4 | 0.0996 [0.0599-0.139] | 0.253 [0.119-0.458] | 0.058 [0.0401-0.0964] | 1 [1-1] | n/a | 0.0573 [0.0371-0.152] | 25.8 [18.8-42.4] | 20.1 [12.5-40.5] | 122 [95.6-133] | 2.74 [2.56-3.71] |

### noise_shared

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.692 [0.631-0.805] | 0.812 [0.701-0.904] | 0.632 [0.485-0.826] | 0.881 [0.818-0.911] | 0.97 [0.944-0.976] | 0.0573 [0.0371-0.152] | 10.7 [8.93-12.5] | 8.12 [7.43-9.94] | 131 [129-151] | 4.86 [3.83-5.08] |
| priors baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 0.9 | 0.724 [0.689-0.787] | 0.759 [0.649-0.877] | 0.718 [0.581-0.871] | 0.911 [0.867-0.929] | 0.968 [0.937-0.973] | 0.0573 [0.0371-0.152] | 12.3 [10.2-13.4] | 10.2 [8.67-11.1] | 128 [118-140] | 4.85 [4.69-5.04] |

### decay

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| offset_reciprocal | 0.622 [0.548-0.722] | 0.742 [0.659-0.786] | 0.547 [0.423-0.738] | 0.78 [0.726-0.811] | 0.865 [0.838-0.95] | 0.0573 [0.0371-0.152] | 14.2 [12.2-17.1] | 13.6 [11.4-16] | 134 [114-141] | 5.01 [4.46-5.57] |
| line_source | 0.646 [0.572-0.751] | 0.772 [0.677-0.813] | 0.573 [0.441-0.77] | 0.811 [0.762-0.858] | 0.922 [0.873-0.962] | 0.0573 [0.0371-0.152] | 14.8 [11.9-16.6] | 13.9 [10.4-15.5] | 130 [120-139] | 5.17 [4.66-7.83] |
| exponential | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.99 [4.52-7.68] |
| priors model baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |

### common_noise

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.729 [0.676-0.818] | 0.812 [0.723-0.906] | 0.685 [0.538-0.861] | 0.908 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 11.6 [9.26-13] | 9.42 [7.47-10.8] | 129 [120-138] | 5.32 [4.61-10.3] |
| priors baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 10 | 0.73 [0.675-0.815] | 0.811 [0.719-0.904] | 0.688 [0.538-0.859] | 0.91 [0.844-0.929] | 0.972 [0.938-0.974] | 0.0573 [0.0371-0.152] | 11.3 [9.56-12.9] | 9.08 [7.81-10.3] | 127 [115-134] | 5.82 [4.72-10.6] |
| 20 | 0.728 [0.677-0.813] | 0.808 [0.718-0.906] | 0.685 [0.541-0.86] | 0.909 [0.843-0.928] | 0.972 [0.938-0.974] | 0.0573 [0.0371-0.152] | 11 [9.88-13.2] | 8.81 [7.83-9.63] | 137 [131-144] | 5.04 [4.75-11.5] |
| 40 | 0.729 [0.673-0.815] | 0.812 [0.729-0.91] | 0.682 [0.534-0.857] | 0.91 [0.839-0.928] | 0.972 [0.937-0.974] | 0.0573 [0.0371-0.152] | 11.9 [11.2-14.8] | 9.64 [8.72-10.6] | 146 [138-160] | 5.45 [5.29-11.4] |

### drift

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.734 [0.674-0.814] | 0.805 [0.727-0.906] | 0.696 [0.537-0.86] | 0.917 [0.846-0.943] | 0.974 [0.94-0.986] | 0.0573 [0.0371-0.152] | 12.5 [9.01-16] | 8.78 [7.78-11.9] | 129 [122-148] | 6.08 [4.63-9.69] |
| priors baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 10 | 0.729 [0.678-0.814] | 0.811 [0.721-0.906] | 0.685 [0.541-0.86] | 0.918 [0.837-0.94] | 0.973 [0.931-0.986] | 0.0573 [0.0371-0.152] | 12.4 [9.31-16.3] | 10.7 [7.34-11.9] | 129 [119-135] | 5.57 [4.23-9.32] |
| 20 | 0.729 [0.679-0.813] | 0.813 [0.715-0.91] | 0.684 [0.541-0.856] | 0.914 [0.827-0.934] | 0.972 [0.929-0.976] | 0.0573 [0.0371-0.151] | 11.9 [9.59-16.3] | 10.7 [7.74-13.4] | 129 [117-140] | 5.61 [4.42-9.03] |
| 40 | 0.722 [0.677-0.809] | 0.814 [0.704-0.916] | 0.673 [0.537-0.852] | 0.874 [0.798-0.934] | 0.938 [0.919-0.971] | 0.0573 [0.0371-0.148] | 12.6 [9.96-13.5] | 9.67 [8.14-12.2] | 132 [124-148] | 6.66 [5.95-8.68] |
| 60 | 0.723 [0.672-0.804] | 0.814 [0.698-0.917] | 0.671 [0.538-0.843] | 0.845 [0.785-0.925] | 0.927 [0.878-0.968] | 0.0573 [0.0371-0.147] | 11 [10.3-11.8] | 9.08 [8.41-10.1] | 129 [127-135] | 5.61 [4.62-8.21] |

### drift_speed

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| -10 | 0.651 [0.649-0.714] | 0.757 [0.687-0.905] | 0.586 [0.507-0.704] | 0.772 [0.745-0.805] | 0.86 [0.806-0.942] | 0.0573 [0.0371-0.152] | 10.4 [8.38-11.6] | 8.52 [7.77-9.8] | 125 [112-131] | 5.84 [5.4-10.2] |
| 0 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 10 | 0.728 [0.684-0.787] | 0.806 [0.721-0.907] | 0.681 [0.549-0.818] | 0.836 [0.73-0.931] | 0.91 [0.648-0.932] | 0.0573 [0.0371-0.152] | 12 [9.91-14] | 10.7 [7.63-12.2] | 136 [133-146] | 7.65 [5.03-9.8] |

### dead

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.731 [0.697-0.816] | 0.811 [0.719-0.916] | 0.689 [0.563-0.859] | 0.912 [0.846-0.931] | 0.972 [0.942-0.974] | 0.0573 [0.0371-0.152] | 11.2 [9.22-13.2] | 9.61 [7.6-10.4] | 135 [116-137] | 6.54 [5.17-8.09] |
| priors baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 0.1 | 0.713 [0.65-0.758] | 0.8 [0.689-0.912] | 0.64 [0.545-0.766] | 0.914 [0.838-0.934] | 0.971 [0.94-0.976] | 0.0573 [0.0371-0.152] | 13.7 [10.8-14.6] | 10.4 [8.03-13.8] | 127 [124-137] | 5.08 [4.61-8.12] |
| 0.2 | 0.691 [0.636-0.752] | 0.797 [0.679-0.91] | 0.622 [0.505-0.757] | 0.899 [0.836-0.934] | 0.968 [0.943-0.987] | 0.0573 [0.0371-0.152] | 11.8 [11.2-16.4] | 10 [8.34-12.2] | 128 [124-139] | 6.14 [4.66-7.4] |
| 0.3 | 0.636 [0.557-0.73] | 0.771 [0.69-0.887] | 0.584 [0.406-0.649] | 0.899 [0.877-0.956] | 0.972 [0.956-0.984] | 0.0573 [0.0371-0.152] | 14.4 [11.2-19.4] | 11.2 [8-16.8] | 118 [116-124] | 6.45 [5.93-8.8] |

### noisy

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.734 [0.678-0.816] | 0.813 [0.73-0.914] | 0.689 [0.539-0.859] | 0.909 [0.846-0.931] | 0.972 [0.938-0.974] | 0.0573 [0.0371-0.152] | 11.5 [9.22-12.7] | 8.91 [7.6-10.2] | 133 [112-139] | 6.56 [4.68-7.64] |
| priors baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 0.1 | 0.712 [0.652-0.797] | 0.801 [0.716-0.906] | 0.662 [0.509-0.835] | 0.91 [0.843-0.931] | 0.971 [0.944-0.985] | 0.0573 [0.0371-0.152] | 16.8 [13.5-23.4] | 13.5 [10.8-17.9] | 136 [118-141] | 4.97 [4.75-9.34] |
| 0.2 | 0.687 [0.613-0.771] | 0.787 [0.701-0.89] | 0.632 [0.467-0.79] | 0.924 [0.836-0.928] | 0.97 [0.946-0.984] | 0.0573 [0.0371-0.152] | 22.6 [17-28.6] | 16.3 [15.2-23.4] | 129 [116-147] | 5.06 [4.94-9.92] |
| 0.3 | 0.645 [0.601-0.706] | 0.764 [0.673-0.875] | 0.577 [0.458-0.692] | 0.906 [0.819-0.931] | 0.967 [0.938-0.983] | 0.0573 [0.0371-0.152] | 24.1 [21-31.3] | 20.4 [15.9-23.5] | 129 [113-136] | 5.7 [5.1-8.48] |

### gain

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.73 [0.675-0.817] | 0.811 [0.718-0.909] | 0.689 [0.537-0.862] | 0.91 [0.842-0.929] | 0.972 [0.942-0.974] | 0.0573 [0.0371-0.152] | 11.3 [8.94-13.1] | 9.5 [7.82-10.3] | 133 [111-145] | 5.53 [5.17-8.2] |
| 0.03 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 0.2 | 0.725 [0.674-0.81] | 0.811 [0.713-0.906] | 0.681 [0.537-0.847] | 0.909 [0.842-0.923] | 0.97 [0.937-0.974] | 0.0573 [0.0371-0.152] | 11.5 [9.72-16.2] | 9.24 [7.86-10.4] | 140 [127-147] | 5.77 [4.74-7.9] |

### offset

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.73 [0.677-0.812] | 0.812 [0.716-0.907] | 0.687 [0.54-0.858] | 0.91 [0.846-0.929] | 0.972 [0.938-0.974] | 0.0573 [0.0371-0.152] | 11.7 [9.98-12.8] | 9.29 [8.45-10.5] | 130 [118-141] | 6.29 [5.49-8.16] |
| 15 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 100 | 0.728 [0.676-0.81] | 0.808 [0.711-0.907] | 0.686 [0.539-0.859] | 0.91 [0.845-0.928] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.2 [9.63-14.4] | 9.96 [7.82-10.9] | 130 [128-143] | 5.76 [4.82-6.1] |

### hash

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.73 [0.679-0.818] | 0.813 [0.721-0.911] | 0.687 [0.542-0.86] | 0.91 [0.848-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 11.9 [8.95-14.1] | 9.23 [8-10.4] | 133 [116-147] | 5.41 [4.39-8.31] |
| 1 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 2 | 0.729 [0.674-0.809] | 0.804 [0.718-0.907] | 0.687 [0.537-0.858] | 0.913 [0.845-0.929] | 0.972 [0.938-0.974] | 0.0573 [0.0371-0.152] | 12.1 [9.12-13.2] | 9.38 [7.62-10] | 129 [121-146] | 4.87 [4.8-6.65] |
| 4 | 0.731 [0.673-0.805] | 0.802 [0.718-0.906] | 0.69 [0.535-0.854] | 0.914 [0.843-0.926] | 0.972 [0.938-0.974] | 0.0573 [0.0371-0.152] | 12 [9.59-14.3] | 9.82 [7.63-10.8] | 131 [123-136] | 6.56 [4.55-8.77] |

### composition

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| trajectory ibl_00a96dee | 0.722 [0.57-0.861] | 0.806 [0.675-0.892] | 0.653 [0.493-0.832] | 0.869 [0.401-0.959] | 0.911 [0-0.996] | 0.0789 [0.0579-0.104] | 10.7 [7.56-16.9] | 8.09 [5.87-14.8] | 126 [114-134] | 5.41 [4.81-6.13] |
| trajectory ibl_00c425fd | 0.742 [0.687-0.814] | 0.758 [0.721-0.835] | 0.705 [0.656-0.853] | 0.919 [0.891-0.984] | 0.966 [0.914-0.988] | 0.0591 [0.0403-0.0916] | 10.6 [8.04-15.2] | 9.15 [6.73-12.1] | 133 [123-144] | 6.42 [5.85-7.73] |
| trajectory ibl_01864e9d | 0.755 [0.606-0.822] | 0.923 [0.696-0.965] | 0.639 [0.536-0.715] | 0.842 [0.734-0.894] | 0.914 [0.758-0.989] | 0.137 [0.0557-0.178] | 10 [9.14-16.1] | 8.55 [7.1-12.8] | 134 [114-158] | 5.49 [4.67-8.35] |
| trajectory ibl_0393f34c | 0.784 [0.631-0.831] | 0.872 [0.631-0.955] | 0.713 [0.631-0.736] | 0.852 [0.767-0.896] | 0.961 [0.801-0.978] | 0.0902 [0.0252-0.14] | 13.4 [9.53-17.3] | 12.1 [8.75-15.2] | 141 [125-148] | 6.27 [5.33-9.33] |
| trajectory ibl_03d2d8d1 | 0.724 [0.66-0.798] | 0.749 [0.679-0.901] | 0.686 [0.61-0.816] | 0.912 [0.892-0.954] | 0.955 [0.944-0.976] | 0.0665 [0.0516-0.134] | 12 [6.76-16] | 9.32 [7.27-13.1] | 131 [114-156] | 6.24 [5.72-9.51] |

### movement

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.73 [0.68-0.814] | 0.811 [0.719-0.911] | 0.686 [0.542-0.862] | 0.909 [0.843-0.928] | 0.97 [0.938-0.973] | 0.0568 [0.0347-0.155] | 11 [9.73-12.3] | 8.69 [7.47-10.1] | 129 [116-133] | 5.77 [4.64-6.7] |
| 1 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 2 | 0.709 [0.669-0.809] | 0.795 [0.683-0.894] | 0.673 [0.535-0.86] | 0.925 [0.852-0.929] | 0.966 [0.948-0.971] | 0.0623 [0.0434-0.141] | 11.7 [8.83-14.2] | 9.8 [6.7-9.98] | 128 [118-134] | 5.75 [4.33-6.41] |
| 4 | 0.693 [0.599-0.733] | 0.741 [0.575-0.865] | 0.646 [0.532-0.799] | 0.882 [0.83-0.938] | 0.948 [0.902-0.983] | 0.0903 [0.0756-0.147] | 10.9 [9.29-15.1] | 9.38 [7.37-10.1] | 134 [123-145] | 4.72 [4.21-5.43] |

### adc_lsb

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.731 [0.677-0.812] | 0.809 [0.717-0.908] | 0.689 [0.54-0.858] | 0.91 [0.845-0.928] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 11.9 [10.4-14.1] | 9.94 [8.52-10.5] | 130 [119-146] | 5.21 [4.71-5.65] |
| 2.34 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 4 | 0.728 [0.675-0.817] | 0.812 [0.713-0.91] | 0.686 [0.536-0.862] | 0.91 [0.841-0.932] | 0.972 [0.937-0.974] | 0.0573 [0.0371-0.152] | 11.7 [9.53-12.9] | 9.26 [7.59-9.97] | 125 [117-144] | 5.79 [4.14-6.28] |
| 8 | 0.73 [0.676-0.816] | 0.814 [0.723-0.913] | 0.685 [0.537-0.857] | 0.911 [0.845-0.926] | 0.97 [0.942-0.974] | 0.0573 [0.0371-0.152] | 11.6 [10.4-13.4] | 9.63 [8.5-10.7] | 134 [111-142] | 5.16 [4.12-6.46] |
| 16 | 0.725 [0.67-0.813] | 0.811 [0.722-0.903] | 0.678 [0.533-0.851] | 0.906 [0.847-0.922] | 0.97 [0.942-0.974] | 0.0573 [0.0371-0.152] | 12.2 [10-13.6] | 9.15 [8.26-10.9] | 132 [111-136] | 5.55 [4.84-6.32] |

### adc_bits

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.529 [0.422-0.79] | 0.776 [0.6-0.9] | 0.387 [0.325-0.806] | 0.576 [0.357-0.873] | 0.757 [0.562-0.925] | 0.0573 [0.0371-0.152] | 13.5 [10.4-15.7] | 11 [8.34-15.1] | 130 [115-140] | 4.67 [3.76-6.12] |
| 10 baseline | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.68 [4.22-5.55] |
| 12 | 0.729 [0.674-0.814] | 0.81 [0.72-0.907] | 0.686 [0.536-0.86] | 0.91 [0.845-0.929] | 0.972 [0.94-0.974] | 0.0573 [0.0371-0.152] | 12.4 [9-13.3] | 9.75 [7.74-10.4] | 130 [120-148] | 4.96 [4.8-5.95] |

### combination

| level | F1 | precision | recall | recall SNR>=5 | recall SNR>=7 | overlap frac | axial amp (um) | axial wscan (um) | null err amp (um) | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| low SNR + high hash | 0.101 [0.0612-0.135] | 0.241 [0.118-0.456] | 0.059 [0.0413-0.0964] | 1 [1-1] | n/a | 0.0573 [0.0371-0.152] | 26.5 [21.3-36.7] | 20.9 [19.6-35] | 130 [120-138] | 3.31 [2.07-3.78] |
| high density + high rate (overlap) | 0.416 [0.269-0.571] | 0.996 [0.988-0.999] | 0.268 [0.156-0.401] | 0.415 [0.281-0.676] | 0.548 [0.44-0.851] | 0.699 [0.435-0.876] | 12.2 [10.3-15.4] | 10.4 [8.87-13.7] | 153 [145-161] | 5.12 [4.05-6.53] |
| drift 40 um + 20% dead | 0.687 [0.615-0.747] | 0.796 [0.665-0.912] | 0.598 [0.512-0.75] | 0.83 [0.789-0.938] | 0.925 [0.688-0.971] | 0.0573 [0.0371-0.148] | 11.9 [11.3-20.7] | 10.8 [10.2-12.6] | 131 [115-140] | 5.66 [4.98-6.99] |
| coarse ADC 16 uV + low SNR | 0.371 [0.317-0.449] | 0.625 [0.45-0.762] | 0.262 [0.225-0.365] | 0.924 [0.828-0.958] | 1 [0.962-1] | 0.0573 [0.0371-0.152] | 14.6 [11.6-20] | 10.9 [10-15.7] | 134 [103-137] | 4.54 [3.87-4.86] |
| line_source decay + drift 20 um | 0.649 [0.574-0.749] | 0.773 [0.68-0.814] | 0.577 [0.443-0.768] | 0.812 [0.757-0.858] | 0.922 [0.887-0.96] | 0.0573 [0.0371-0.151] | 14.6 [12.1-16.8] | 12.9 [11-15.8] | 129 [121-136] | 4.87 [4.21-5.99] |
| exponential decay + drift 20 um | 0.729 [0.679-0.813] | 0.813 [0.715-0.91] | 0.684 [0.541-0.856] | 0.914 [0.827-0.934] | 0.972 [0.929-0.976] | 0.0573 [0.0371-0.151] | 11.9 [9.59-16.3] | 10.7 [7.74-13.4] | 129 [117-140] | 5.61 [4.42-8.38] |

## Overlap (outcome, not a knob)

| factor | level | overlap fraction | recall overlapped | recall isolated |
|---|---|---|---|---|
| density | 0.25 | 0.0116 [0-0.0196] | 0.5 [0.5-0.5] | 0.716 [0.493-0.98] |
| density | 0.5 | 0.0302 [0.0199-0.0436] | 0.457 [0.333-0.5] | 0.762 [0.559-0.946] |
| density | 1 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| density | 2 | 0.167 [0.0931-0.248] | 0.443 [0.391-0.5] | 0.663 [0.546-0.799] |
| density | 4 | 0.328 [0.146-0.474] | 0.381 [0.326-0.453] | 0.54 [0.451-0.716] |
| rate | 0.25 | 0.0162 [0.00985-0.0596] | 0.5 [0.381-0.5] | 0.784 [0.659-0.932] |
| rate | 1 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| rate | 2 | 0.109 [0.0934-0.269] | 0.42 [0.381-0.485] | 0.648 [0.477-0.822] |
| rate | 4 | 0.196 [0.167-0.43] | 0.388 [0.322-0.454] | 0.55 [0.369-0.742] |
| similarity | 0 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| similarity | 0.5 | 0.0573 [0.0371-0.152] | 0.448 [0.413-0.514] | 0.715 [0.584-0.884] |
| similarity | 1 | 0.0573 [0.0371-0.152] | 0.448 [0.418-0.514] | 0.713 [0.591-0.888] |
| snr | 0.25 | 0.0573 [0.0371-0.152] | 0.0341 [0-0.0625] | 0.0597 [0.0448-0.1] |
| snr | 0.5 | 0.0573 [0.0371-0.152] | 0.218 [0.175-0.286] | 0.262 [0.226-0.395] |
| snr | 1 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| snr | 2 | 0.0573 [0.0371-0.152] | 0.495 [0.485-0.514] | 0.923 [0.824-0.943] |
| noise | 1 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| noise | 2 | 0.0573 [0.0371-0.152] | 0.219 [0.175-0.286] | 0.265 [0.227-0.4] |
| noise | 4 | 0.0573 [0.0371-0.152] | 0.0341 [0-0.0625] | 0.0587 [0.0422-0.099] |
| noise_shared | 0 | 0.0573 [0.0371-0.152] | 0.423 [0.38-0.486] | 0.644 [0.503-0.839] |
| noise_shared | priors baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| noise_shared | 0.9 | 0.0573 [0.0371-0.152] | 0.458 [0.421-0.486] | 0.734 [0.61-0.886] |
| decay | offset_reciprocal | 0.0573 [0.0371-0.152] | 0.361 [0.303-0.429] | 0.559 [0.445-0.75] |
| decay | line_source | 0.0573 [0.0371-0.152] | 0.381 [0.327-0.4] | 0.584 [0.462-0.784] |
| decay | exponential | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| decay | priors model baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| common_noise | 0 | 0.0573 [0.0371-0.152] | 0.453 [0.404-0.486] | 0.699 [0.562-0.876] |
| common_noise | priors baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| common_noise | 10 | 0.0573 [0.0371-0.152] | 0.453 [0.404-0.486] | 0.702 [0.562-0.873] |
| common_noise | 20 | 0.0573 [0.0371-0.152] | 0.453 [0.404-0.486] | 0.699 [0.566-0.875] |
| common_noise | 40 | 0.0573 [0.0371-0.152] | 0.448 [0.399-0.514] | 0.696 [0.558-0.87] |
| drift | 0 | 0.0573 [0.0371-0.152] | 0.445 [0.406-0.486] | 0.711 [0.56-0.875] |
| drift | priors baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| drift | 10 | 0.0573 [0.0371-0.152] | 0.453 [0.394-0.486] | 0.699 [0.568-0.875] |
| drift | 20 | 0.0573 [0.0371-0.151] | 0.448 [0.396-0.486] | 0.699 [0.567-0.87] |
| drift | 40 | 0.0573 [0.0371-0.148] | 0.463 [0.403-0.486] | 0.686 [0.56-0.866] |
| drift | 60 | 0.0573 [0.0371-0.147] | 0.463 [0.397-0.486] | 0.683 [0.562-0.857] |
| drift_speed | -10 | 0.0573 [0.0371-0.152] | 0.412 [0.347-0.429] | 0.598 [0.526-0.715] |
| drift_speed | 0 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| drift_speed | 10 | 0.0573 [0.0371-0.152] | 0.433 [0.4-0.486] | 0.696 [0.575-0.831] |
| dead | 0 | 0.0573 [0.0371-0.152] | 0.448 [0.416-0.486] | 0.704 [0.589-0.873] |
| dead | priors baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| dead | 0.1 | 0.0573 [0.0371-0.152] | 0.409 [0.4-0.429] | 0.654 [0.57-0.779] |
| dead | 0.2 | 0.0573 [0.0371-0.152] | 0.413 [0.385-0.429] | 0.635 [0.527-0.77] |
| dead | 0.3 | 0.0573 [0.0371-0.152] | 0.386 [0.334-0.406] | 0.593 [0.419-0.666] |
| noisy | 0 | 0.0573 [0.0371-0.152] | 0.448 [0.406-0.486] | 0.703 [0.562-0.873] |
| noisy | priors baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| noisy | 0.1 | 0.0573 [0.0371-0.152] | 0.443 [0.404-0.486] | 0.675 [0.528-0.848] |
| noisy | 0.2 | 0.0573 [0.0371-0.152] | 0.433 [0.38-0.457] | 0.644 [0.483-0.803] |
| noisy | 0.3 | 0.0573 [0.0371-0.152] | 0.408 [0.373-0.486] | 0.587 [0.473-0.7] |
| gain | 0 | 0.0573 [0.0371-0.152] | 0.453 [0.406-0.486] | 0.703 [0.56-0.877] |
| gain | 0.03 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| gain | 0.2 | 0.0573 [0.0371-0.152] | 0.458 [0.401-0.514] | 0.695 [0.561-0.86] |
| offset | 0 | 0.0573 [0.0371-0.152] | 0.453 [0.404-0.486] | 0.701 [0.564-0.872] |
| offset | 15 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| offset | 100 | 0.0573 [0.0371-0.152] | 0.453 [0.404-0.486] | 0.7 [0.563-0.873] |
| hash | 0 | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.701 [0.566-0.875] |
| hash | 1 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| hash | 2 | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.701 [0.559-0.872] |
| hash | 4 | 0.0573 [0.0371-0.152] | 0.448 [0.404-0.486] | 0.705 [0.559-0.868] |
| composition | trajectory ibl_00a96dee | 0.0789 [0.0579-0.104] | 0.471 [0.409-0.517] | 0.67 [0.499-0.865] |
| composition | trajectory ibl_00c425fd | 0.0591 [0.0403-0.0916] | 0.515 [0.468-0.531] | 0.722 [0.661-0.877] |
| composition | trajectory ibl_01864e9d | 0.137 [0.0557-0.178] | 0.461 [0.451-0.475] | 0.666 [0.541-0.772] |
| composition | trajectory ibl_0393f34c | 0.0902 [0.0252-0.14] | 0.449 [0.438-0.464] | 0.738 [0.637-0.783] |
| composition | trajectory ibl_03d2d8d1 | 0.0665 [0.0516-0.134] | 0.461 [0.388-0.529] | 0.707 [0.623-0.845] |
| movement | 0 | 0.0568 [0.0347-0.155] | 0.467 [0.398-0.485] | 0.699 [0.568-0.876] |
| movement | 1 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| movement | 2 | 0.0623 [0.0434-0.141] | 0.435 [0.394-0.475] | 0.688 [0.558-0.877] |
| movement | 4 | 0.0903 [0.0756-0.147] | 0.427 [0.383-0.446] | 0.663 [0.557-0.843] |
| adc_lsb | 1 | 0.0573 [0.0371-0.152] | 0.448 [0.406-0.486] | 0.703 [0.564-0.872] |
| adc_lsb | 2.34 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| adc_lsb | 4 | 0.0573 [0.0371-0.152] | 0.443 [0.401-0.486] | 0.701 [0.56-0.877] |
| adc_lsb | 8 | 0.0573 [0.0371-0.152] | 0.448 [0.404-0.486] | 0.699 [0.56-0.871] |
| adc_lsb | 16 | 0.0573 [0.0371-0.152] | 0.458 [0.399-0.514] | 0.691 [0.556-0.864] |
| adc_bits | 6 | 0.0573 [0.0371-0.152] | 0.317 [0.25-0.486] | 0.396 [0.329-0.818] |
| adc_bits | 10 baseline | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| adc_bits | 12 | 0.0573 [0.0371-0.152] | 0.448 [0.409-0.486] | 0.7 [0.559-0.875] |
| combination | low SNR + high hash | 0.0573 [0.0371-0.152] | 0.039 [0-0.0649] | 0.0593 [0.0435-0.099] |
| combination | high density + high rate (overlap) | 0.699 [0.435-0.876] | 0.243 [0.154-0.342] | 0.308 [0.168-0.447] |
| combination | drift 40 um + 20% dead | 0.0573 [0.0371-0.148] | 0.403 [0.375-0.429] | 0.61 [0.534-0.762] |
| combination | coarse ADC 16 uV + low SNR | 0.0573 [0.0371-0.152] | 0.216 [0.15-0.314] | 0.267 [0.227-0.367] |
| combination | line_source decay + drift 20 um | 0.0573 [0.0371-0.151] | 0.388 [0.316-0.4] | 0.588 [0.465-0.782] |
| combination | exponential decay + drift 20 um | 0.0573 [0.0371-0.151] | 0.448 [0.396-0.486] | 0.699 [0.567-0.87] |

## Merge rule: misses at SNR >= 7

Pooled over all runs: 18305 misses at SNR>=7. Share with another detection inside the 0.5 ms merge window: **0.87**. Experiment (not the frozen detector): NMS suppression within 0.5 ms and 100 um.

| condition | misses share in window | recall SNR>=7 frozen | recall SNR>=7 NMS | F1 frozen | F1 NMS |
|---|---|---|---|---|---|
| adc_bits:10 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| adc_bits:12 | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| adc_bits:6 | 0.29 [0.15-0.67] | 0.76 [0.56-0.92] | 0.79 [0.59-0.95] | 0.53 [0.42-0.79] | 0.54 [0.43-0.8] |
| adc_lsb:1 | 0.84 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.81] | 0.75 [0.7-0.83] |
| adc_lsb:16 | 0.85 [0.67-1] | 0.97 [0.94-0.97] | 0.98 [0.97-0.99] | 0.73 [0.67-0.81] | 0.74 [0.7-0.83] |
| adc_lsb:2.34 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| adc_lsb:4 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.96-0.99] | 0.73 [0.67-0.82] | 0.74 [0.7-0.83] |
| adc_lsb:8 | 0.85 [0.67-1] | 0.97 [0.94-0.97] | 0.98 [0.97-0.99] | 0.73 [0.68-0.82] | 0.75 [0.7-0.83] |
| baseline:baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| combination:coarse ADC 16 uV + low SNR | 0.75 [0.75-0.75] | 1 [0.96-1] | 1 [0.96-1] | 0.37 [0.32-0.45] | 0.38 [0.32-0.46] |
| combination:drift 40 um + 20% dead | 0.54 [0.23-0.9] | 0.92 [0.69-0.97] | 0.94 [0.71-0.99] | 0.69 [0.62-0.75] | 0.71 [0.62-0.76] |
| combination:exponential decay + drift 20 um | 0.87 [0.75-1] | 0.97 [0.93-0.98] | 0.99 [0.96-0.99] | 0.73 [0.68-0.81] | 0.75 [0.71-0.83] |
| combination:high density + high rate (overlap) | 0.91 [0.91-0.93] | 0.55 [0.44-0.85] | 0.67 [0.54-0.89] | 0.42 [0.27-0.57] | 0.52 [0.34-0.64] |
| combination:line_source decay + drift 20 um | 0.93 [0.36-1] | 0.92 [0.89-0.96] | 0.94 [0.91-0.99] | 0.65 [0.57-0.75] | 0.64 [0.58-0.72] |
| combination:low SNR + high hash | n/a | n/a | n/a | 0.1 [0.061-0.14] | 0.1 [0.061-0.14] |
| common_noise:0 | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.82] | 0.75 [0.7-0.83] |
| common_noise:10 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| common_noise:20 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.81] | 0.74 [0.7-0.83] |
| common_noise:40 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.82] | 0.75 [0.7-0.83] |
| common_noise:priors baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| composition:trajectory ibl_00a96dee | 0.87 [0.33-1] | 0.91 [0-1] | 0.96 [0-1] | 0.72 [0.57-0.86] | 0.73 [0.57-0.89] |
| composition:trajectory ibl_00c425fd | 0.8 [0.5-1] | 0.97 [0.91-0.99] | 0.98 [0.94-1] | 0.74 [0.69-0.81] | 0.75 [0.7-0.82] |
| composition:trajectory ibl_01864e9d | 0.9 [0.5-0.9] | 0.91 [0.76-0.99] | 0.95 [0.89-0.99] | 0.75 [0.61-0.82] | 0.78 [0.61-0.9] |
| composition:trajectory ibl_0393f34c | 0.78 [0-0.9] | 0.96 [0.8-0.98] | 0.98 [0.92-0.99] | 0.78 [0.63-0.83] | 0.81 [0.63-0.89] |
| composition:trajectory ibl_03d2d8d1 | 0.91 [0.86-1] | 0.96 [0.94-0.98] | 0.98 [0.96-0.99] | 0.72 [0.66-0.8] | 0.75 [0.66-0.8] |
| dead:0 | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.7-0.82] | 0.75 [0.72-0.83] |
| dead:0.1 | 0.9 [0.75-1] | 0.97 [0.94-0.98] | 0.99 [0.97-0.99] | 0.71 [0.65-0.76] | 0.73 [0.66-0.77] |
| dead:0.2 | 0.91 [0.67-1] | 0.97 [0.94-0.99] | 0.98 [0.97-0.99] | 0.69 [0.64-0.75] | 0.71 [0.64-0.77] |
| dead:0.3 | 1 [0.67-1] | 0.97 [0.96-0.98] | 0.98 [0.98-0.99] | 0.64 [0.56-0.73] | 0.64 [0.58-0.75] |
| dead:priors baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| decay:exponential | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| decay:line_source | 0.92 [0.38-1] | 0.92 [0.87-0.96] | 0.94 [0.9-0.98] | 0.65 [0.57-0.75] | 0.64 [0.58-0.72] |
| decay:offset_reciprocal | 0.91 [0.39-1] | 0.86 [0.84-0.95] | 0.91 [0.85-0.98] | 0.62 [0.55-0.72] | 0.61 [0.55-0.69] |
| decay:priors model baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| density:0.25 | 1 [1-1] | 0.99 [0.99-1] | 1 [0.99-1] | 0.51 [0.3-0.64] | 0.51 [0.3-0.63] |
| density:0.5 | 1 [1-1] | 0.99 [0.96-1] | 0.99 [0.99-1] | 0.7 [0.47-0.76] | 0.71 [0.47-0.76] |
| density:1 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| density:2 | 0.95 [0.93-1] | 0.91 [0.88-0.97] | 0.95 [0.93-0.98] | 0.73 [0.67-0.82] | 0.75 [0.72-0.84] |
| density:4 | 0.88 [0.8-0.94] | 0.82 [0.75-0.95] | 0.89 [0.84-0.97] | 0.64 [0.56-0.78] | 0.7 [0.63-0.84] |
| drift:0 | 0.85 [0.75-1] | 0.97 [0.94-0.99] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| drift:10 | 0.87 [0.75-1] | 0.97 [0.93-0.99] | 0.99 [0.96-0.99] | 0.73 [0.68-0.81] | 0.75 [0.7-0.83] |
| drift:20 | 0.87 [0.75-1] | 0.97 [0.93-0.98] | 0.99 [0.96-0.99] | 0.73 [0.68-0.81] | 0.75 [0.71-0.83] |
| drift:40 | 0.64 [0.5-0.9] | 0.94 [0.92-0.97] | 0.96 [0.93-0.99] | 0.72 [0.68-0.81] | 0.74 [0.69-0.82] |
| drift:60 | 0.64 [0.35-0.88] | 0.93 [0.88-0.97] | 0.95 [0.89-0.99] | 0.72 [0.67-0.8] | 0.75 [0.68-0.82] |
| drift:priors baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| drift_speed:-10 | 0.34 [0.22-0.76] | 0.86 [0.81-0.94] | 0.87 [0.81-0.97] | 0.65 [0.65-0.71] | 0.66 [0.66-0.73] |
| drift_speed:0 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| drift_speed:10 | 0.43 [0.2-0.67] | 0.91 [0.65-0.93] | 0.93 [0.66-0.95] | 0.73 [0.68-0.79] | 0.74 [0.71-0.8] |
| gain:0 | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.82] | 0.74 [0.7-0.83] |
| gain:0.03 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| gain:0.2 | 0.85 [0.67-1] | 0.97 [0.94-0.97] | 0.98 [0.96-0.99] | 0.72 [0.67-0.81] | 0.74 [0.7-0.83] |
| hash:0 | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.82] | 0.75 [0.7-0.83] |
| hash:1 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| hash:2 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.74 [0.7-0.82] |
| hash:4 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.8] | 0.74 [0.7-0.82] |
| movement:0 | 0.94 [0.88-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.81] | 0.74 [0.71-0.83] |
| movement:1 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| movement:2 | 0.89 [0.83-1] | 0.97 [0.95-0.97] | 0.99 [0.97-0.99] | 0.71 [0.67-0.81] | 0.72 [0.69-0.82] |
| movement:4 | 0.87 [0.83-1] | 0.95 [0.9-0.98] | 0.98 [0.94-1] | 0.69 [0.6-0.73] | 0.71 [0.62-0.75] |
| noise:1 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| noise:2 | 0.8 [0.8-0.8] | 1 [0.95-1] | 1 [0.95-1] | 0.38 [0.31-0.47] | 0.38 [0.31-0.48] |
| noise:4 | n/a | n/a | n/a | 0.1 [0.06-0.14] | 0.1 [0.06-0.14] |
| noise_shared:0 | 0.86 [0.78-1] | 0.97 [0.94-0.98] | 0.99 [0.97-0.99] | 0.69 [0.63-0.81] | 0.7 [0.66-0.82] |
| noise_shared:0.9 | 0.9 [0.6-1] | 0.97 [0.94-0.97] | 0.98 [0.96-0.99] | 0.72 [0.69-0.79] | 0.75 [0.7-0.8] |
| noise_shared:priors baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| noisy:0 | 0.87 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.82] | 0.75 [0.7-0.83] |
| noisy:0.1 | 0.8 [0.75-1] | 0.97 [0.94-0.98] | 0.99 [0.97-0.99] | 0.71 [0.65-0.8] | 0.72 [0.67-0.82] |
| noisy:0.2 | 0.8 [0.75-1] | 0.97 [0.95-0.98] | 0.99 [0.97-0.99] | 0.69 [0.61-0.77] | 0.7 [0.64-0.79] |
| noisy:0.3 | 0.8 [0.5-1] | 0.97 [0.94-0.98] | 0.98 [0.96-0.99] | 0.65 [0.6-0.71] | 0.65 [0.62-0.72] |
| noisy:priors baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| offset:0 | 0.86 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.81] | 0.75 [0.7-0.83] |
| offset:100 | 0.87 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.68-0.81] | 0.74 [0.7-0.83] |
| offset:15 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| rate:0.25 | 0.75 [0.5-1] | 1 [0.99-1] | 1 [0.99-1] | 0.61 [0.51-0.65] | 0.61 [0.51-0.65] |
| rate:1 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| rate:2 | 0.94 [0.92-1] | 0.94 [0.89-0.98] | 0.98 [0.93-0.99] | 0.73 [0.61-0.84] | 0.76 [0.66-0.87] |
| rate:4 | 0.93 [0.9-1] | 0.88 [0.82-0.95] | 0.95 [0.89-0.98] | 0.67 [0.52-0.8] | 0.72 [0.58-0.86] |
| similarity:0 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| similarity:0.5 | 0.9 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.74 [0.69-0.82] | 0.76 [0.72-0.84] |
| similarity:1 | 0.9 [0.75-1] | 0.97 [0.94-0.98] | 0.99 [0.97-0.99] | 0.74 [0.7-0.82] | 0.76 [0.73-0.84] |
| snr:0.25 | n/a | n/a | n/a | 0.1 [0.063-0.14] | 0.1 [0.063-0.14] |
| snr:0.5 | 0.8 [0.8-0.8] | 1 [0.95-1] | 1 [0.95-1] | 0.38 [0.3-0.47] | 0.38 [0.31-0.48] |
| snr:1 baseline | 0.85 [0.75-1] | 0.97 [0.94-0.97] | 0.99 [0.97-0.99] | 0.73 [0.67-0.81] | 0.75 [0.7-0.83] |
| snr:2 | 0.87 [0.84-0.92] | 0.93 [0.86-0.93] | 0.97 [0.92-0.98] | 0.84 [0.84-0.86] | 0.86 [0.85-0.88] |

## Spike-free control (false positives per second per channel)

| factor | level | FP/s/channel | detections | on dead channels | noise SD median (uV) |
|---|---|---|---|---|---|
| hash | 0 | 1.49 [1.38-1.56] | 286 [265-299] | 0 [0-0] | 21.2 [14.5-24.3] |
| hash | 1 baseline | 1.51 [1.4-1.65] | 290 [269-316] | 0 [0-0] | 21.2 [14.5-24.3] |
| hash | 2 | 1.52 [1.42-1.75] | 292 [272-336] | 0 [0-0] | 21.2 [14.5-24.3] |
| hash | 4 | 1.55 [1.42-1.85] | 298 [272-355] | 0 [0-0] | 21.2 [14.5-24.3] |
| noise | 1 baseline | 1.51 [1.4-1.65] | 290 [269-316] | 0 [0-0] | 21.2 [14.5-24.3] |
| noise | 2 | 1.48 [1.35-1.59] | 284 [259-306] | 0 [0-0] | 42.5 [29-48.5] |
| noise | 4 | 1.48 [1.37-1.61] | 285 [263-310] | 0 [0-0] | 85 [58.1-97] |

## Decoder (120 s; true ids vs degraded trains)

Degraded trains keep each true spike with the condition's measured recall and add false positives to match its measured precision (see the JSON for applied values).

| factor | level | units | speed R^2 true | speed R^2 degraded | side acc true | choice acc true | side shuffle |
|---|---|---|---|---|---|---|---|
| density | 0.25 | 10.5 [7-15] | 0.403 [0.313-0.616] | 0.249 [0.117-0.364] | 0.513 [0.259-0.704] | 0.519 [0.423-0.519] | 0.611 [0.407-0.692] |
| density | 0.5 | 20.5 [13-29] | 0.629 [0.315-0.791] | 0.403 [0.214-0.724] | 0.548 [0.444-0.667] | 0.566 [0.481-0.63] | 0.566 [0.407-0.778] |
| density | 1 baseline | 40.5 [28-55] | 0.658 [0.387-0.766] | 0.583 [0.254-0.726] | 0.601 [0.259-0.741] | 0.574 [0.5-0.667] | 0.546 [0.407-0.704] |
| density | 2 | 88 [54-108] | 0.725 [0.531-0.814] | 0.649 [0.511-0.739] | 0.472 [0.407-0.667] | 0.51 [0.481-0.63] | 0.643 [0.407-0.741] |
| density | 4 | 180 [104-217] | 0.813 [0.634-0.903] | 0.741 [0.533-0.853] | 0.474 [0.259-0.667] | 0.584 [0.37-0.63] | 0.624 [0.407-0.741] |
| movement | 0 | 40.5 [28-55] | 0.00609 [-0.0173-0.0286] | 0.00468 [-0.00888-0.0385] | 0.47 [0.37-0.741] | 0.566 [0.444-0.63] | 0.603 [0.407-0.704] |
| movement | 1 baseline | 40.5 [28-55] | 0.658 [0.387-0.766] | 0.583 [0.254-0.726] | 0.601 [0.259-0.741] | 0.574 [0.5-0.667] | 0.546 [0.407-0.704] |
| movement | 2 | 40.5 [28-55] | 0.736 [0.202-0.876] | 0.788 [0.687-0.836] | 0.472 [0.259-0.741] | 0.623 [0.556-0.704] | 0.528 [0.407-0.741] |
| movement | 4 | 40.5 [28-55] | -7.94 [-80.5-0.336] | 0.666 [0.486-0.717] | 0.602 [0.333-0.741] | 0.603 [0.556-0.63] | 0.566 [0.407-0.741] |
| rate | 0.25 | 40.5 [28-55] | 0.403 [0.0988-0.627] | 0.278 [0.0134-0.575] | 0.585 [0.259-0.667] | 0.63 [0.5-0.741] | 0.509 [0.37-0.704] |
| rate | 1 baseline | 40.5 [28-55] | 0.658 [0.387-0.766] | 0.583 [0.254-0.726] | 0.601 [0.259-0.741] | 0.574 [0.5-0.667] | 0.546 [0.407-0.704] |
| rate | 2 | 40.5 [28-55] | 0.761 [0.547-0.821] | 0.688 [0.417-0.757] | 0.453 [0.259-0.741] | 0.546 [0.333-0.63] | 0.547 [0.407-0.741] |
| rate | 4 | 40.5 [28-55] | 0.831 [0.64-0.895] | 0.709 [0.493-0.794] | 0.622 [0.296-0.741] | 0.584 [0.333-0.63] | 0.547 [0.407-0.667] |
| shared_gain | 0 | 40.5 [28-55] | 0.706 [0.382-0.817] | 0.644 [0.238-0.744] | 0.529 [0.333-0.741] | 0.603 [0.556-0.667] | 0.528 [0.407-0.667] |
| shared_gain | 1 baseline | 40.5 [28-55] | 0.658 [0.387-0.766] | 0.583 [0.254-0.726] | 0.601 [0.259-0.741] | 0.574 [0.5-0.667] | 0.546 [0.407-0.704] |
| shared_gain | 4 | 40.5 [28-55] | -0.0257 [-0.169-0.00855] | -0.0573 [-0.144-0.0136] | 0.454 [0.37-0.704] | 0.603 [0.481-0.63] | 0.471 [0.407-0.741] |

## Failure examples (3 per subsystem)

- **detector:real_v2**, seed 11, composition = trajectory ibl_00a96dee {'probe.trajectory': 'ibl_00a96dee'}, time 0.20277, neuron 19: missed truth spike at SNR 8.4. Cause: suppressed by the 0.5 ms global merge: a detection in the window is matched to another true spike. Facts: `{"closest_site_status": 0, "detection_in_merge_window": true, "overlapped": false, "snr": 8.3842, "window_detection_matched_to_other_truth": true}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro composition:trajectory_ibl_00a96dee --seed 11`
- **detector:real_v2**, seed 11, composition = trajectory ibl_00a96dee {'probe.trajectory': 'ibl_00a96dee'}, time 0.61167, neuron 35: missed truth spike at SNR 10.6. Cause: suppressed by the 0.5 ms global merge: a detection in the window is matched to another true spike. Facts: `{"closest_site_status": 0, "detection_in_merge_window": true, "overlapped": true, "snr": 10.588, "window_detection_matched_to_other_truth": true}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro composition:trajectory_ibl_00a96dee --seed 11`
- **detector:real_v2**, seed 11, composition = trajectory ibl_00a96dee {'probe.trajectory': 'ibl_00a96dee'}, time 1.2017, neuron 25: missed truth spike at SNR 7.2. Cause: suppressed by the 0.5 ms global merge: a detection in the window is matched to another true spike. Facts: `{"closest_site_status": 0, "detection_in_merge_window": true, "overlapped": true, "snr": 7.2059, "window_detection_matched_to_other_truth": true}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro composition:trajectory_ibl_00a96dee --seed 11`
- **localizer:amplitude**, seed 13, combination = low SNR + high hash {'population.amplitude_scale': 0.25, 'recording.hash_scale': 4.0}, time 4.305633333333334, neuron 27: 3-D error 279.4 um. Cause: low SNR (< 5 sigma): trough barely above noise on the peak channels. Facts: `{"closest_site_status": 0, "drift_um_at_spike": -16.43917686766689, "overlapped": false, "snr": 1.8954438363763422}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro combination:low_snr_high_hash --seed 13`
- **localizer:amplitude**, seed 13, combination = low SNR + high hash {'population.amplitude_scale': 0.25, 'recording.hash_scale': 4.0}, time 2.8948666666666667, neuron 25: 3-D error 204.2 um. Cause: low SNR (< 5 sigma): trough barely above noise on the peak channels. Facts: `{"closest_site_status": 0, "drift_um_at_spike": -13.95270621864014, "overlapped": false, "snr": 1.0901099617529513}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro combination:low_snr_high_hash --seed 13`
- **localizer:amplitude**, seed 13, combination = low SNR + high hash {'population.amplitude_scale': 0.25, 'recording.hash_scale': 4.0}, time 2.6608, neuron 27: 3-D error 120.6 um. Cause: low SNR (< 5 sigma): trough barely above noise on the peak channels. Facts: `{"closest_site_status": 0, "drift_um_at_spike": -14.24026124022752, "overlapped": false, "snr": 1.8543459388368737}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro combination:low_snr_high_hash --seed 13`
- **localizer:weighted_scan**, seed 13, combination = low SNR + high hash {'population.amplitude_scale': 0.25, 'recording.hash_scale': 4.0}, time 4.305633333333334, neuron 27: 3-D error 340.9 um. Cause: low SNR (< 5 sigma): trough barely above noise on the peak channels. Facts: `{"closest_site_status": 0, "drift_um_at_spike": -16.43917686766689, "overlapped": false, "snr": 1.8954438363763422}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro combination:low_snr_high_hash --seed 13`
- **localizer:weighted_scan**, seed 13, combination = low SNR + high hash {'population.amplitude_scale': 0.25, 'recording.hash_scale': 4.0}, time 2.8948666666666667, neuron 25: 3-D error 261.2 um. Cause: low SNR (< 5 sigma): trough barely above noise on the peak channels. Facts: `{"closest_site_status": 0, "drift_um_at_spike": -13.95270621864014, "overlapped": false, "snr": 1.0901099617529513}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro combination:low_snr_high_hash --seed 13`
- **localizer:weighted_scan**, seed 13, combination = low SNR + high hash {'population.amplitude_scale': 0.25, 'recording.hash_scale': 4.0}, time 1.8498666666666668, neuron 3: 3-D error 252.1 um. Cause: low SNR (< 5 sigma): trough barely above noise on the peak channels. Facts: `{"closest_site_status": 0, "drift_um_at_spike": -7.169396853785173, "overlapped": false, "snr": 1.1211728715364027}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind full --repro combination:low_snr_high_hash --seed 13`
- **decoder:movement_speed**, seed 14, movement = 4 {'behavior.movement_gain': 4.0}, time None, neuron None: speed R2 -80.451 (drop 80.838). Cause: not localised to an event; this is a session score. Facts: `{"degrade": {"n_false_positive": 2750, "n_kept": 5553, "n_true": 6972, "precision_applied": 0.66882, "recall_applied": 0.79907}, "degraded_speed_r2": 0.4862, "n_spikes": 6972, "n_units": 55}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind decode --repro movement:4 --seed 14`
- **decoder:movement_speed**, seed 11, movement = 4 {'behavior.movement_gain': 4.0}, time None, neuron None: speed R2 -14.580 (drop 15.346). Cause: not localised to an event; this is a session score. Facts: `{"degrade": {"n_false_positive": 2665, "n_kept": 17074, "n_true": 32327, "precision_applied": 0.86497, "recall_applied": 0.53153}, "degraded_speed_r2": 0.69535, "n_spikes": 32327, "n_units": 50}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind decode --repro movement:4 --seed 11`
- **decoder:movement_speed**, seed 13, movement = 4 {'behavior.movement_gain': 4.0}, time None, neuron None: speed R2 -1.303 (drop 1.930). Cause: not localised to an event; this is a session score. Facts: `{"degrade": {"n_false_positive": 2610, "n_kept": 3527, "n_true": 5746, "precision_applied": 0.57473, "recall_applied": 0.62597}, "degraded_speed_r2": 0.63759, "n_spikes": 5746, "n_units": 28}`. Repro: `.venv/bin/python -m simfactory.stress.sweep --priors ibl_v1 --kind decode --repro movement:4 --seed 13`

## Files

- `reports/simfactory/stress_ibl_v1.json` (all numbers)
- `reports/simfactory/fig_stress_ibl_v1.png`
- cache: `/home/user/Neurosig/data/simfactory/stress/c6b68ad00b9d21ce/3c55311a04933f9f`
