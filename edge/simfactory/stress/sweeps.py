"""Declared stress sweeps and breaking-point rules.

These levels and thresholds were fixed before scoring. Do not change them
after seeing results.
"""

from __future__ import annotations

from typing import Any

SEEDS = (21, 5, 11)
DURATION_S = 4.0
N_CHANNELS = 32
BIN_S = 0.05
TRAIN_FRAC = 0.70
DECODE_TARGET = "wheel_velocity"

BREAKING_POINT_RULES = {
    "detector_f1_drop": 0.10,
    "localization_error_rise_um": 20.0,
    "decoder_r2_drop": 0.10,
    "detector_score": "median F1 against resolvable simulator ground truth",
    "localization_score": (
        "median baseline-subtracted localization error against simulator ground truth, µm"
    ),
    "decoder_score": "median ridge_decode R² of synthetic spikes onto generated wheel_velocity",
    "ordering": "first severity level, ordered from the baseline outward, that crosses the threshold",
    "note": (
        "These thresholds are evaluation rules declared before the run. "
        "They are not measured properties of NeuroSig."
    ),
}


def _stress(**fields: Any) -> dict[str, Any]:
    payload = {"enabled": True}
    payload.update(fields)
    return payload


# Each factor lists levels from the baseline outward.
FACTORS: tuple[dict[str, Any], ...] = (
    {
        "name": "neuron_density_and_firing_rate",
        "baseline": "n_neurons=10, rate_scale=1.0",
        "levels": (
            {"id": "baseline", "n_neurons": 10, "stress": _stress(rate_scale=1.0)},
            {"id": "n16_rate1.25", "n_neurons": 16, "stress": _stress(rate_scale=1.25)},
            {"id": "n24_rate1.50", "n_neurons": 24, "stress": _stress(rate_scale=1.50)},
            {"id": "n40_rate2.00", "n_neurons": 40, "stress": _stress(rate_scale=2.00)},
        ),
    },
    {
        "name": "spike_overlap_rate",
        "baseline": "overlap_pair_fraction=0.0",
        "levels": (
            {"id": "baseline", "stress": _stress(overlap_pair_fraction=0.0)},
            {"id": "overlap_0.15", "stress": _stress(overlap_pair_fraction=0.15)},
            {"id": "overlap_0.35", "stress": _stress(overlap_pair_fraction=0.35)},
            {"id": "overlap_0.60", "stress": _stress(overlap_pair_fraction=0.60)},
        ),
    },
    {
        "name": "waveform_similarity",
        "baseline": "waveform_similarity=0.0",
        "levels": (
            {"id": "baseline", "stress": _stress(waveform_similarity=0.0)},
            {"id": "similarity_0.35", "stress": _stress(waveform_similarity=0.35)},
            {"id": "similarity_0.70", "stress": _stress(waveform_similarity=0.70)},
            {"id": "similarity_1.00", "stress": _stress(waveform_similarity=1.00)},
        ),
    },
    {
        "name": "snr_and_correlated_noise",
        "baseline": "noise_uv=prior 7.5, correlated_noise=True",
        "levels": (
            {"id": "baseline", "noise_uv": None, "correlated_noise": True},
            {"id": "noise_12", "noise_uv": 12.0, "correlated_noise": True},
            {"id": "noise_20", "noise_uv": 20.0, "correlated_noise": True},
            {"id": "noise_32", "noise_uv": 32.0, "correlated_noise": True},
        ),
    },
    {
        "name": "amplitude_decay_model_mismatch",
        "baseline": "generate offset_reciprocal; AmplitudeLocalizer stays offset-reciprocal",
        "levels": (
            {"id": "baseline", "amplitude_model": "offset_reciprocal"},
            {"id": "line_source", "amplitude_model": "line_source"},
        ),
    },
    {
        "name": "probe_drift_speed_and_direction",
        "baseline": "default random drift from the recording prior",
        "levels": (
            {"id": "baseline"},
            {
                "id": "speed20_dir+1",
                "stress": _stress(drift_speed_um_per_s=20.0, drift_direction=1.0),
            },
            {
                "id": "speed40_dir+1",
                "stress": _stress(drift_speed_um_per_s=40.0, drift_direction=1.0),
            },
            {
                "id": "speed40_dir-1",
                "stress": _stress(drift_speed_um_per_s=40.0, drift_direction=-1.0),
            },
            {
                "id": "speed80_dir+1",
                "stress": _stress(drift_speed_um_per_s=80.0, drift_direction=1.0),
            },
        ),
    },
    {
        "name": "dead_and_noisy_channels",
        "baseline": "prior dead_channel_fraction=0.03, noisy_channel_fraction=0.06",
        "levels": (
            {"id": "baseline"},
            {
                "id": "dead0.10_noisy0.10",
                "stress": _stress(dead_channel_fraction=0.10, noisy_channel_fraction=0.10),
            },
            {
                "id": "dead0.20_noisy0.15",
                "stress": _stress(dead_channel_fraction=0.20, noisy_channel_fraction=0.15),
            },
            {
                "id": "dead0.35_noisy0.25",
                "stress": _stress(dead_channel_fraction=0.35, noisy_channel_fraction=0.25),
            },
        ),
    },
    {
        "name": "gain_and_offset_mismatch",
        "baseline": "prior gain_std=0.05, offset_uv_std=4.0",
        "levels": (
            {"id": "baseline"},
            {"id": "gain0.12_offset8", "stress": _stress(gain_std=0.12, offset_uv_std=8.0)},
            {"id": "gain0.25_offset16", "stress": _stress(gain_std=0.25, offset_uv_std=16.0)},
            {"id": "gain0.40_offset30", "stress": _stress(gain_std=0.40, offset_uv_std=30.0)},
        ),
    },
    {
        "name": "background_hash",
        "baseline": "n_background_units=4",
        "levels": (
            {"id": "baseline", "n_background_units": 4},
            {"id": "background_8", "n_background_units": 8},
            {"id": "background_16", "n_background_units": 16},
            {"id": "background_32", "n_background_units": 32},
        ),
    },
    {
        "name": "region_composition",
        "baseline": "default placeholder composition weights",
        "levels": (
            {"id": "baseline"},
            {"id": "visp_only", "region_weights": {"VISp": 1.0}},
            {"id": "ca1_only", "region_weights": {"CA1": 1.0}},
            {"id": "mos_only", "region_weights": {"MOs": 1.0}},
            {"id": "th_only", "region_weights": {"TH": 1.0}},
        ),
    },
    {
        "name": "movement_related_population_bursts",
        "baseline": "default placeholder behavior",
        "levels": (
            {"id": "baseline", "behavior_model": "placeholder"},
            {"id": "kinematics", "behavior_model": "kinematics"},
        ),
    },
    {
        "name": "adc_range_and_quantization",
        "baseline": "enable_adc=False",
        "levels": (
            {"id": "baseline", "enable_adc": False},
            {
                "id": "adc16_fs135",
                "enable_adc": True,
                "adc_bits": 16,
                "adc_full_scale_uv": 135.0,
            },
            {
                "id": "adc12_fs135",
                "enable_adc": True,
                "adc_bits": 12,
                "adc_full_scale_uv": 135.0,
            },
            {
                "id": "adc10_fs135",
                "enable_adc": True,
                "adc_bits": 10,
                "adc_full_scale_uv": 135.0,
            },
            {
                "id": "adc8_fs80",
                "enable_adc": True,
                "adc_bits": 8,
                "adc_full_scale_uv": 80.0,
            },
        ),
    },
)

COMBINATIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "low_snr_with_correlated_noise",
        "declared": "low SNR with correlated noise",
        "level": {
            "id": "noise32_corr_common2",
            "noise_uv": 32.0,
            "correlated_noise": True,
            "stress": _stress(common_mode_scale=2.0),
        },
    },
    {
        "name": "drift_with_dead_channels",
        "declared": "drift with dead channels",
        "level": {
            "id": "drift80_dead0.35",
            "stress": _stress(
                drift_speed_um_per_s=80.0,
                drift_direction=1.0,
                dead_channel_fraction=0.35,
                noisy_channel_fraction=0.25,
            ),
        },
    },
    {
        "name": "spike_overlap_with_waveform_similarity",
        "declared": "spike overlap with waveform similarity",
        "level": {
            "id": "overlap0.60_similarity1.00",
            "stress": _stress(overlap_pair_fraction=0.60, waveform_similarity=1.00),
        },
    },
)
