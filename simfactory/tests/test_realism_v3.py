"""Evaluation of ibl_v3: distances, resampling and the open-once guard. No unopened data is read here."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from simfactory.calibrate import covariance, extended, final_check, realism_v3 as R, splits


def units(n_mice: int = 12, per_mouse: int = 40, shift: float = 0.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    pid = np.repeat([f"m{i}" for i in range(n_mice)], per_mouse)
    return {"pid": pid, **{k: np.exp(rng.normal(shift, 1.0, pid.size)) for k in R.STATISTICS}}


class DistanceTests(unittest.TestCase):
    def test_a_shift_increases_the_distance(self) -> None:
        a, b, c = units(), units(), units(shift=1.0)
        self.assertEqual(max(R.distances(a, b).values()), 0.0)
        self.assertGreater(min(R.distances(c, b).values()), 0.2)

    def test_real_against_real_is_small_and_reproducible(self) -> None:
        with mock.patch.object(R, "DRAWS", 10):
            first, second = (R.real_against_real(units(), 4) for _ in range(2))
        self.assertEqual(first, second)
        self.assertLess(max(first), 0.3)

    def test_resampling_repeats_mice(self) -> None:
        self.assertEqual(R._pick(units(), ["m1", "m1", "m2"])["lv"].size, 120)

    def test_surface_pools_same_and_different_regions(self) -> None:
        n = len(covariance.DISTANCE_EDGES_UM) - 1
        part = {"pair": np.ones((2, n, 3)), "weight": np.stack([np.ones(n), 3 * np.ones(n)])}
        np.testing.assert_allclose(R.surface([part, part]), 0.5)


class GuardTests(unittest.TestCase):
    def test_second_run_is_refused_before_any_download(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "final_check_v3.json"
            with mock.patch.object(R, "TEST_JSON", path), mock.patch.object(final_check, "frozen_commit", return_value="c"), \
                    mock.patch.object(R, "test_side", side_effect=OSError("network")) as load, \
                    mock.patch("sys.argv", ["realism_v3", "--open-test-mice"]):
                with self.assertRaises(OSError):
                    R.main()
                with self.assertRaises(SystemExit):
                    R.main()
                self.assertEqual(load.call_count, 1)
                self.assertEqual(json.loads(path.read_text())["status"], "crashed")

    def test_test_mice_are_disjoint_from_everything_opened(self) -> None:
        chosen = json.loads(extended.SELECTION_PATH.read_text())
        manifest = json.loads(splits.MANIFEST_PATH.read_text())
        subject = {r["pid"]: r["subject"] for r in manifest["insertions"]}
        split = {r["pid"]: r["split"] for r in manifest["insertions"]}
        test = {subject[p] for p in chosen["test"]}
        opened = {subject[p] for part in ("calibration", "validation") for p in manifest["fetch_selection"][part]}
        self.assertFalse(test & ({subject[p] for p in chosen["calibration"]} | opened))
        self.assertEqual({split[p] for p in chosen["test"]}, {splits.VALIDATION})
        self.assertEqual({split[p] for p in chosen["calibration"]}, {splits.CALIBRATION})


if __name__ == "__main__":
    unittest.main()
