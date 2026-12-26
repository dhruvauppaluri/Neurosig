# Brain Factory slice-1 validation (synthetic fixtures only)

**Label: not real-data calibrated.** Priors are placeholders. These numbers are from generated sessions in this worktree, scored against simulator ground truth. They are not IBL or Steinmetz results.

Factory version: `0.1.0-slice1`  
Priors: `slice1-placeholder-v1`  
Command that produced the fixture block:

```sh
.venv/bin/python -m edge.simfactory --seed 1 --duration 0.5 --channels 32 --out .neurosig-bf-1/runs/session-seed1 --smoke --validate-fixtures
```

Exit code: 0

## Seed checks on 0.4 s fixtures (seeds 11 and 29)

| Check | Result |
| --- | --- |
| Same seed 11 ground-truth checksum match | true |
| Same seed 11 trace checksum match | true |
| Different seed trace differs | true |
| Noise-seed override leaves ground truth unchanged | true |
| Noise-seed override changes trace | true |

## Fixture session A (seed 11, 0.4 s, 8 resolvable neurons)

- Median firing rate: 3.75 Hz
- Mean firing rate: 5.0 Hz
- ISI count: 9; median ISI 0.0791 s; median CV 0.482
- Median waveform half-width: 0.367 ms
- Median neuron amplitude: 62.7 µV
- Trace std: 8.61 µV
- Dead-channel fraction: 0.03125
- Drift span: 7.18 µm

## Fixture session B (seed 29, 0.4 s, 8 resolvable neurons)

- Median firing rate: 3.75 Hz
- Mean firing rate: 3.75 Hz
- ISI count: 6; median ISI 0.0514 s; median CV 0.409
- Median waveform half-width: 0.333 ms
- Median neuron amplitude: 83.8 µV
- Trace std: 8.90 µV
- Dead-channel fraction: 0.03125
- Drift span: 3.27 µm

These ISI counts are small because the fixtures are 0.4 s. They are not distribution matches to real recordings.

## Detector smoke on fixture session A

Detector: `scripts.real_detector.detect_real` with `frozen_real_detector`. Not the MEArec/RTL detector.

Against resolvable simulator spikes: 16 TP, 40 FP, 0 FN, precision 0.286, recall 1.0, F1 0.444.

Against all simulator spikes including background: 24 TP, 32 FP, 2 FN, precision 0.429, recall 0.923, F1 0.585.

## Localizer smoke on fixture session A

Method: existing `amplitude` localizer. Error is against simulator ground truth only.

- Isolated events: 13
- Raw median error: 23.68 µm
- Baseline-subtracted median error: 25.11 µm
- Spike-free null, baseline-subtracted: 13 events, spread 154.84 µm. A +20 ms shift is kept only when the snippet window (1.0 ms before to 1.5 ms after) contains no ground-truth spike; otherwise a replacement time at least 3 ms from every ground-truth spike is used.

On this short fixture, baseline subtraction did not reduce median error relative to the raw path. The null spread is larger than the spike-event error.

## What this report does not claim

- No real-data calibration
- No locked real test evaluation
- No claim that synthetic distributions match Neuropixels recordings
- Localization numbers are simulator-ground-truth errors, not real-data accuracy
