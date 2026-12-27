# Neurosig

Neurosig is a spike-detection pipeline for Neuropixels-style brain recordings, designed to
run in hardware. It filters 32 channels of neural signal, finds spikes, and reports them as
compact events. The filter and detector are written in SystemVerilog, checked bit-for-bit
against a Python model, and run on a Cyclone V FPGA. Alongside the hardware path, I tested
spike localization and stimulus decoding in software on public recordings from real mice.

**For a guided tour with charts, start with the [showcase](SHOWCASE.md).** Every number in it
links to the report file it came from.

## Why

A neural probe produces far more raw data than an implant can transmit or a small chip can
store. Detecting spikes on the chip and sending only the events cuts that data down
enormously, but only if the hardware detector is trustworthy. This project asks two
questions: can a fixed-point hardware detector reproduce its software reference exactly,
and what does the information it keeps (spike times, channels and positions) actually let
you decode?

![Python, Verilator and the C5G board produce the same nine spike events](figures/result1_hw_matches_sw.png)

## Results

**Hardware**

- **The FPGA matches the software exactly.** On a seeded 1-second, 32-channel test recording
  (1,024,000 samples), the Python model, the Verilator RTL simulation and the Cyclone V board
  produce the same 9 spike events, with no missing or extra events, each within one sample
  of the true spike time.
- **Timing closed at 50 MHz**, from a first build that reached only 2.84 MHz. I clocked the
  32-slot event merger and pipelined the filter, ending with +5.05 ns of slack on 52% of the
  device.
- **Formal proofs** (SVA k-induction) of the filter controller's handshake, back-pressure and
  reset behaviour, and of the spike-count decoder's scoring.

**Real recordings (software)**

- **Detection:** on four held-out recordings from the International Brain Laboratory,
  never used during design, the detector scores F1 = 0.498 against a spike sorter, about
  three times the chance level of 0.17. The integer version scores within 0.0003 of floating
  point.
- **Localization:** repeated spikes from the same neuron are placed within 20–25 µm of each
  other, while spike-free control events scatter by 73–80 µm.
- **A caught artifact:** an earlier localization result looked very stable, but a null
  control showed spike-free events were just as "stable", so the stability came from static
  channel offsets. I withdrew those numbers and made baseline subtraction mandatory.
- **Cross-animal decoding (work in progress, branch `phase16-detect-decode`):** a transformer
  pretrained on 105 mice and calibrated with one trial per position reaches 40% balanced
  accuracy on 81-way stimulus position in 16 new mice, against 16% when trained from
  scratch (chance is about 1%).

Sources: [C5G validation](reports/c5g-fpga-validation.md),
[RTL pipeline](reports/rtl-pipeline-validation.json),
[Phase 6 detection](reports/phase6/phase6-validation.md),
[Phase 10 localization](reports/phase10/phase10-validation.md),
[corrections log](reports/DEPRECATIONS.md).

## What runs where

| Block | Where it runs |
| --- | --- |
| Bandpass filter (two biquads, 300–6000 Hz, 32 kHz), threshold detector, event merge | Cyclone V FPGA (measured) and RTL simulation |
| Linear spike-count decoder | RTL, simulated and formally proved; not on the board |
| Improved detector `fixed-v1.1` (200–4500 Hz, median common-average referencing) | Integer software model with 116 test-vector files; no RTL yet |
| Localization and decoding | Software only (Python) |

## Limits

- 32 channels, with no analog front end and no chip layout yet.
- The board runs the earlier detector; the better `fixed-v1.1` detector is software only.
- The FPGA test streams data over JTAG, far slower than real time. Only the on-chip rate was
  measured (about 6 clocks per sample at 50 MHz).
- Spikes at 3–4σ are missed; they are about 20% of the sorter's spikes.
- On real data there is no ground truth for where a neuron is, so localization results
  measure consistency, not accuracy.

## Next

1. Implement `fixed-v1.1` in SystemVerilog and check it against its test vectors.
2. Add an integer center-of-mass localizer on chip, the cheapest of the five methods.
3. Move to SKY130 / OpenROAD layout once that RTL matches.

## Repository layout

| Path | Contents |
| --- | --- |
| `scripts/` | test-recording generation, ADC model, float and fixed-point DSP, regression |
| `rtl/` | SystemVerilog filter, detector, event merge, count decoder |
| `fpga/` | Cyclone V (C5G) build and JTAG playback ([README](fpga/README.md)) |
| `formal/` | SVA proofs ([README](formal/README.md)) |
| `edge/` | localization and the host software link |
| `simfactory/` | seeded generator of synthetic mouse sessions with exact ground truth ([Brain Factory](docs/brain-factory.md)) |
| `viz/` | 3D research viewer ([README](viz/README.md)) |
| `docs/` | frozen specs and interface notes, plus the [phase history](docs/PHASE_HISTORY.md) |
| `reports/` | measured results ([index](reports/README.md)) |
| `tests/` | unit tests and RTL test vectors |

## Running it

Needs network access, Python 3, a C/C++ compiler, and `make`.

```sh
bash scripts/setup.sh                          # local uv and .venv
.venv/bin/python scripts/smoke_mearec.py       # seeded 1 s, 32-channel test recording
.venv/bin/python scripts/run_regression.py
```

Software reference, step by step:

```sh
.venv/bin/python scripts/quantize_adc.py        # signed 16-bit ADC model, ±135 µV
.venv/bin/python scripts/filter_iir.py          # 300 Hz high-pass + 6 kHz low-pass biquads
.venv/bin/python scripts/detect_spikes.py       # 6σ threshold, 1 ms refractory, 0.5 ms merge
.venv/bin/python scripts/fixed_point_model.py   # Q2.30 coefficients, 24-bit states
.venv/bin/python scripts/stress_fixed_point.py --trials 100
```

Full-recording RTL check against the Python events:

```sh
.venv/bin/python rtl/tb/generate_pipeline_reference.py
verilator --binary --timing -j 4 -Wno-fatal --top-module neurosig_pipeline_reference_tb \
  --Mdir /tmp/neurosig-verilator-pipeline \
  rtl/tb/neurosig_pipeline_reference_tb.sv rtl/neurosig_pipeline.sv rtl/sample_input.sv \
  rtl/spike_band_filter.sv rtl/biquad_controller.sv rtl/biquad_controller_pipelined.sv \
  rtl/biquad_state.sv rtl/biquad_arithmetic.sv rtl/spike_detector_multichannel.sv \
  rtl/spike_detector_channel.sv rtl/spike_event_merge.sv rtl/spike_event_merge_serial.sv
/tmp/neurosig-verilator-pipeline/Vneurosig_pipeline_reference_tb \
  +ADC=data/quantized/adc_codes.hex +THRESHOLDS=/tmp/neurosig-thresholds.txt \
  +EVENTS=/tmp/neurosig-merged-events.txt +OBSERVED=/tmp/neurosig-rtl-events.txt
.venv/bin/python rtl/tb/evaluate_pipeline_events.py
```

For the real-recording experiments, run `./scripts/setup_ibl.sh` first; the data cache stays
under `data/neuropixels/`. Generated recordings, caches and virtual environments are kept out
of Git.
