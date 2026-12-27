# NEUROSIG-BF-5 lead specification

## Problem

The verified kinematics commit 527e677eed788a9f545a13ca823c73122c439e8d can generate optional kinematics sessions, but there is no adversarial stress-test suite. Follow-up prompt 4 asks for a Brain Factory stress-test suite for NeuroSig detection, localization, and decoding.

## Current architecture

- Generator: `edge/simfactory/generate.py`. Default behavior is `behavior_model="placeholder"`. Optional kinematics is `FactoryConfig.extra["behavior_model"]="kinematics"`. Optional dynamics models are selected by `extra["dynamics_model"]`. If both kinematics and a dynamics model are set, kinematics wins and the dynamics model is ignored. Do not rely on that combination.
- Existing knobs include `n_neurons`, `n_background_units`, `noise_uv`, `correlated_noise`, `drift`, `channel_defects`, `enable_adc`, `adc_bits`, `adc_full_scale_uv`, `amplitude_model` (`offset_reciprocal` or `line_source`), and `extra["region_weights"]`.
- Detection smoke path: `edge/simfactory/smoke.py` runs `scripts.real_detector.detect_real` with `frozen_real_detector`. Do not mix those numbers with the MEArec/RTL detector.
- Localization smoke path: existing `AmplitudeLocalizer`, with baseline subtraction and a spike-free null control. The snippet window is `[t - 1.0 ms, t + 1.5 ms)`. `AmplitudeLocalizer` predicts amplitudes with the offset-reciprocal pattern.
- Decoding already used by the factory: `edge.simfactory.dynamics.metrics.ridge_decode`, including the kinematics wheel and paw decode. The edge logistic window decoder in `edge/pipeline.py` is a different task. Do not replace the factory ridge decoder with it, and do not rewrite either decoder.
- Known kinematics risks, not failures of BF-4: fitted `population_lag_s` is 0.0, so wheel and paw traces are not delayed behind the latent movement state; fitted movement duration 1.0 s is censored; mouse decode R² is near or below zero.

## Proposed solution

Add a stress-test suite under `edge/simfactory/`, preferably `edge/simfactory/stress/`, that calls the existing generator and the frozen pipeline. Do not change the default generator output relative to 527e677. If a stress factor needs a new option, put it behind an explicit stress setting that the default path does not use.

Sweep each factor one at a time, and run a small declared set of combinations:

- neuron density and firing rate
- spike overlap rate
- waveform similarity
- SNR and correlated noise
- amplitude-decay model mismatch: generate with `line_source` while `AmplitudeLocalizer` keeps its offset-reciprocal prediction, and compare with generation that uses `offset_reciprocal`
- probe drift speed and direction
- dead and noisy channels
- gain and offset mismatch
- background hash, meaning the unresolved background units already represented by `n_background_units`
- region composition, through `region_weights` or the existing region assignment
- movement-related population bursts, using the optional kinematics behavior rather than changing the default generator
- ADC range and quantization, through `enable_adc`, `adc_bits`, and `adc_full_scale_uv`

Selected combinations, declared before scoring: low SNR with correlated noise; drift with dead channels; spike overlap with waveform similarity. If a factor cannot be varied without rewriting the generator contract, record it as not run and say why. Do not invent a sweep.

For every condition, generate multiple seeds. Use at least seeds 21, 5, and 11. Record every seed and the configuration.

Run the frozen NeuroSig pipeline:

- Detection: `detect_real` with `frozen_real_detector`. Report detector F1 against simulator ground truth. Say whether the score is against resolvable spikes or all spikes.
- Localization: existing `AmplitudeLocalizer`. Report localization error against simulator ground truth only. Include baseline subtraction and a spike-free null control for every condition. A null window must contain no ground-truth spike.
- Decoding: existing factory `ridge_decode` on synthetic spikes against the generated behavior target. Report which target was used. Do not tune the detector, localizer, or decoder.

Also report runtime and failure examples for every condition.

Breaking point, declared here before the run: for each subsystem and each one-factor sweep, the first severity level, ordered from the baseline outward, where the median across seeds crosses the threshold relative to that factor's baseline condition.

- Detector: median F1 falls by at least 0.10 absolute.
- Localization: median error rises by at least 20 µm.
- Decoder: median R² falls by at least 0.10 absolute.

If a sweep never crosses its threshold, say that no breaking point was found in the swept range. Do not move the threshold after seeing the results. These thresholds are evaluation rules, not measured properties of NeuroSig.

For each subsystem, recommend the smallest hardware or algorithm change that addresses its first breaking point. Label the recommendation as a recommendation. Do not implement it, and do not change an approved hardware/software interface.

Do not tune on the locked real test sessions. Do not download or load the locked test split. Label every synthetic stress result as simulator-dependent. Do not call synthetic localization error real-data accuracy.

Keep exact neuron identity, position, waveform, and spike ground truth in generated sessions.

## Out of scope

The dashboard. No merge, no push to main, no write to PR #8. Do not open a pull request. Do not rewrite RTL, FPGA, formal verification, localization, or decoding. Do not overwrite BF-1, BF-2, BF-3, or BF-4 reports. Do not install a large dependency.

## Delivery

Create branch `r2d2/neurosig-brain-factory-5` from 527e677eed788a9f545a13ca823c73122c439e8d, commit the stress-test work, and push only that branch.

Write a builder report to `.neurosig-bf-5/builder-report.md`. Separate measured results, assumptions, factors that were not run, and failure modes. Do not mark the phase verified.
