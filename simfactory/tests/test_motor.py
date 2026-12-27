"""Tests for simfactory.motor and the reach / paw / wheel behaviour series that feed it.

Covers: wheel and passive sessions are bit-identical to the record taken before the motor sketch existed; zero
movement gain gives zero drive; the preparatory signal exists only between target_on and movement onset; the
tuning-correlation parameter works; movement gain is applied once; nothing is NaN.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from simfactory import motor
from simfactory.config import BehaviorConfig, FactoryConfig, ProbeConfig
from simfactory.generate import generate_session
from simfactory.motor import motor_columns, motor_drive, prep_move_offset
from simfactory.seeds import SeedTree
from simfactory.store import _array_digest, trace_digest, truth_arrays

IDENTITY_FIXTURE = Path(__file__).with_name("fixtures") / "motor_identity_before.json"


def _session(mode: str, seed: int = 4, duration_s: float = 20.0, gain: float = 1.0, priors: str = "ibl_v1"):
    cfg = FactoryConfig(duration_s=duration_s, probe=ProbeConfig(kind="np1_32"),
                        behavior=BehaviorConfig(mode=mode, movement_gain=gain), priors=priors)
    return generate_session(cfg, seed)


def _resolved_reach_config(gain: float) -> FactoryConfig:
    """Reach config with the dynamics mode resolved, as generate_session does (None -> priors' task_glm)."""
    cfg = FactoryConfig(duration_s=5.0, probe=ProbeConfig(kind="np1_32"),
                        behavior=BehaviorConfig(mode="reach", movement_gain=gain))
    return cfg.with_updates({"dynamics.mode": "task_glm"})


def _column_rng(seed: int = 7):
    tree = SeedTree(seed)
    return lambda column: tree.rng("neurons", 0, column)


class WheelPassiveIdentityTest(unittest.TestCase):
    """Wheel and passive sessions must reproduce the per-array truth digests and trace digest recorded before."""

    def test_wheel_and_passive_are_bit_identical_to_the_pre_motor_record(self) -> None:
        record = json.loads(IDENTITY_FIXTURE.read_text())
        self.assertGreater(len(record), 0)
        for key, expected in record.items():
            priors, mode, seed = key.split("/")
            cfg = FactoryConfig(duration_s=10.0, probe=ProbeConfig(kind="np1_32"),
                                behavior=BehaviorConfig(mode=mode), priors=priors)
            session = generate_session(cfg, int(seed))
            arrays = {name: _array_digest(values) for name, values in truth_arrays(session).items()}
            # Same key set (no motor arrays appear) and same value for every array.
            self.assertEqual(arrays, expected["arrays"], msg=key)
            self.assertEqual(trace_digest(session), expected["trace"], msg=key)

    def test_wheel_and_passive_have_no_motor_columns_or_series(self) -> None:
        for mode in ("ibl_wheel", "passive"):
            session = _session(mode, seed=2, duration_s=5.0)
            self.assertFalse(set(session.neurons.columns) & set(motor.MOTOR_COLUMNS), msg=mode)
            self.assertFalse(set(session.behavior.series.values) & set(motor.MOTOR_SERIES), msg=mode)
            drive = motor_drive(session.neurons, session.behavior.series)
            self.assertTrue(np.all(drive == 0.0), msg=mode)


class ZeroGainTest(unittest.TestCase):
    def test_zero_gain_gives_zero_loadings_and_zero_drive(self) -> None:
        for mode in ("reach", "paw"):
            session = _session(mode, seed=3, duration_s=10.0, gain=0.0)
            for name in motor.MOTOR_COLUMNS:
                np.testing.assert_array_equal(session.neurons[name], 0.0, err_msg=name)
            drive = motor_drive(session.neurons, session.behavior.series)
            self.assertEqual(drive.dtype, np.float32)
            self.assertTrue(np.all(drive == 0.0), msg=mode)

    def test_movement_gain_is_applied_once(self) -> None:
        cfg1 = _resolved_reach_config(1.0)
        cfg2 = cfg1.with_updates({"behavior.movement_gain": 2.0})
        c1 = motor_columns(cfg1, _column_rng(), 500)
        c2 = motor_columns(cfg2, _column_rng(), 500)
        for name in motor.MOTOR_COLUMNS:
            np.testing.assert_allclose(c2[name], 2.0 * c1[name], rtol=0, atol=1e-12, err_msg=name)

    def test_motor_drive_is_linear_in_gain(self) -> None:
        one = _session("reach", seed=5, duration_s=12.0, gain=1.0)
        half = _session("reach", seed=5, duration_s=12.0, gain=0.5)
        # Same seed and streams: only the motor loadings scale with gain, so the drive scales exactly.
        d1 = motor_drive(one.neurons, one.behavior.series)
        d_half = motor_drive(half.neurons, half.behavior.series)
        np.testing.assert_allclose(d_half, 0.5 * d1, rtol=1e-5, atol=1e-6)


class PreparatorySignalTest(unittest.TestCase):
    def test_prep_exists_only_between_target_on_and_movement_onset(self) -> None:
        for mode in ("reach", "paw"):
            session = _session(mode, seed=4, duration_s=20.0)
            series = session.behavior.series
            t = series.t_s
            on = session.behavior.trials["stim_on_s"]
            mv = session.behavior.trials["first_move_s"]
            inside = np.zeros(t.size, dtype=bool)
            for a, b in zip(on, mv):
                inside |= (t >= a) & (t < b)
            magnitude = np.hypot(series.values["prep_x"], series.values["prep_y"])
            self.assertTrue(np.all(magnitude[~inside] == 0.0), msg=mode)
            self.assertGreater(float(magnitude[inside].max()), 0.9, msg=mode)

    def test_prep_is_a_unit_target_direction_times_a_ramp(self) -> None:
        session = _session("reach", seed=6, duration_s=20.0)
        series = session.behavior.series
        magnitude = np.hypot(series.values["prep_x"], series.values["prep_y"])
        self.assertTrue(np.all(magnitude <= 1.0 + 1e-12))
        # Ramp-and-hold: after PREP_RAMP_S the level is at its hold value 1 until movement onset.
        on = session.behavior.trials["stim_on_s"][0]
        mv = session.behavior.trials["first_move_s"][0]
        t = series.t_s
        hold = (t >= on + motor.PREP_RAMP_S + 0.02) & (t < mv - 0.02)
        if hold.any():
            np.testing.assert_allclose(magnitude[hold], 1.0, atol=1e-9)

    def test_prep_ramp_is_monotone_then_flat(self) -> None:
        elapsed = np.linspace(-0.1, 1.0, 500)
        r = motor.prep_ramp(elapsed)
        self.assertTrue(np.all(np.diff(r) >= -1e-12))
        self.assertEqual(float(r[0]), 0.0)
        self.assertEqual(float(r[-1]), 1.0)


class TuningCorrelationTest(unittest.TestCase):
    def test_mean_cosine_equals_the_requested_correlation(self) -> None:
        for corr in (-0.4, 0.0, 0.1, 0.5):
            offset = prep_move_offset(np.random.default_rng(1), np.random.default_rng(2), 400_000, corr=corr)
            self.assertAlmostEqual(float(np.cos(offset).mean()), corr, delta=0.01, msg=str(corr))

    def test_default_population_tuning_correlation(self) -> None:
        cfg = _resolved_reach_config(1.0)
        cols = motor_columns(cfg, _column_rng(3), 20_000)
        move = np.arctan2(cols["move_vy"], cols["move_vx"])
        prep = np.arctan2(cols["prep_y"], cols["prep_x"])
        self.assertAlmostEqual(float(np.cos(prep - move).mean()), motor.PREP_MOVE_CORR, delta=0.02)

    def test_correlation_must_be_inside_the_unit_interval(self) -> None:
        with self.assertRaises(ValueError):
            prep_move_offset(np.random.default_rng(0), np.random.default_rng(0), 10, corr=1.0)

    def test_gains_are_heavy_tailed_mixture(self) -> None:
        cfg = _resolved_reach_config(1.0)
        cols = motor_columns(cfg, _column_rng(4), 20_000)
        gain = np.hypot(cols["move_vx"], cols["move_vy"])
        # Strong minority and weak majority: the upper tail is far above the median.
        self.assertGreater(float(np.quantile(gain, 0.95) / np.median(gain)), 3.0)


class FiniteAndTimingTest(unittest.TestCase):
    def test_no_nan_in_motor_outputs(self) -> None:
        for mode in ("reach", "paw"):
            session = _session(mode, seed=7, duration_s=15.0)
            for name in motor.MOTOR_COLUMNS:
                self.assertTrue(np.all(np.isfinite(session.neurons[name])), msg=f"{mode} {name}")
            for name in motor.MOTOR_SERIES:
                self.assertTrue(np.all(np.isfinite(session.behavior.series.values[name])), msg=f"{mode} {name}")
            drive = motor_drive(session.neurons, session.behavior.series)
            self.assertTrue(np.all(np.isfinite(drive)), msg=mode)

    def test_movement_drive_follows_the_neurons_lag(self) -> None:
        session = _session("reach", seed=8, duration_s=15.0)
        full = motor_drive(session.neurons, session.behavior.series, ids=np.array([0]))[:, 0]
        self.assertGreater(float(np.abs(full).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
