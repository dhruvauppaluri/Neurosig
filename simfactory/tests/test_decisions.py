"""Detector-choice comparison: same events as the detector itself, and scores on cases with a known answer."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.phase5.detectors import run_detector
from simfactory.calibrate import decisions
from simfactory.config import FactoryConfig, ProbeConfig
from simfactory.evaluate import _active_channels, detect, load_frozen_v2
from simfactory.generate import generate_session
from simfactory.report import observed_trace


class SharedStagesTest(unittest.TestCase):
    def test_every_setting_gives_the_events_of_run_detector(self) -> None:
        session = generate_session(FactoryConfig(duration_s=1.0, priors="ibl_v3", probe=ProbeConfig(kind="np1_32")), 7)
        x, xyz = observed_trace(session).astype(np.float64), session.placement.array.xyz_um()
        found = decisions.detect_all(x, xyz)
        ref = detect(x, xyz, 30_000.0, "real_v2")
        self.assertEqual(sorted(zip(ref.sample, ref.channel)), sorted(zip(found["frozen"]["s"], found["frozen"]["ch"])))
        live = np.flatnonzero(_active_channels(x))           # dead channels are masked before the detector; one block here
        for name, change in decisions.VARIANTS.items():
            events = run_detector(x[:, live], load_frozen_v2().replace(**change), xyz[live])["events"]
            self.assertEqual(sorted((e.sample, live[e.channel]) for e in events), sorted(zip(found[name]["s"], found[name]["ch"])), name)


class ScoreTest(unittest.TestCase):
    @staticmethod
    def _tables(matched: list[int]) -> list[list[dict]]:
        one = {"n_good": 100, "n_other": 100, "variants": {
            v: {"n": 200, "tp_all": m, "tp_good": m // 2} for v, m in zip(decisions.VARIANTS, matched)}}
        return [[one], [one]]

    def test_change_and_agreement(self) -> None:
        n = len(decisions.VARIANTS)
        up, down = self._tables([100 + i for i in range(n)]), self._tables([100 - i for i in range(n)])
        real = decisions.f1_change(up, "all")
        self.assertAlmostEqual(real["f1"][0], 0.5)
        self.assertAlmostEqual(real["change"][3], 0.015)
        same, opposite = (decisions.agreement(real, decisions.f1_change(t, "all")) for t in (up, down))
        self.assertAlmostEqual(same["rank_correlation"], 1.0)
        self.assertEqual(same["same_sign_when_clear"], n - 1)
        self.assertAlmostEqual(same["real_change_of_that_choice"], same["best_real_change"])
        self.assertAlmostEqual(opposite["rank_correlation"], -1.0)
        self.assertEqual(opposite["same_sign_when_clear"], 0)
        self.assertEqual(opposite["chosen_on_synthetic"], "frozen")


if __name__ == "__main__":
    unittest.main()
