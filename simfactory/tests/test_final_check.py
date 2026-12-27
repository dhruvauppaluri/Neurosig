"""Guards and selection of the one-time evaluation on locked mice. No locked data is read here."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from simfactory.calibrate import final_check as F


class FinalCheckTests(unittest.TestCase):
    ROWS = [{"pid": f"p{i}", "subject": f"s{i // 3}"} for i in range(30)]

    def test_one_insertion_per_subject_and_enough_units(self) -> None:
        good = {r["pid"]: 100 for r in self.ROWS}
        good.update({"p0": 59, "p3": 0, "p4": 10, "p5": 59})
        chosen = F.choose(self.ROWS, good, 20)
        self.assertEqual(len({r["subject"] for r in chosen}), len(chosen))
        self.assertEqual(len(chosen), 9)                         # subject s1 has no eligible insertion
        self.assertNotIn("p0", [r["pid"] for r in chosen])

    def test_choice_does_not_depend_on_row_order_or_on_unit_counts_above_the_limit(self) -> None:
        a = F.choose(self.ROWS, {r["pid"]: 60 for r in self.ROWS}, 5)
        b = F.choose(self.ROWS[::-1], {r["pid"]: 60 + i for i, r in enumerate(self.ROWS)}, 5)
        self.assertEqual([r["pid"] for r in a], [r["pid"] for r in b])

    def test_second_run_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "final_check.json"
            path.write_text("{}")
            with mock.patch.object(F, "OUT_JSON", path), mock.patch.object(F, "load_real") as load, \
                    mock.patch("sys.argv", ["final_check", "--open-locked-mice"]):
                with self.assertRaises(SystemExit):
                    F.main()
                load.assert_not_called()

    def test_a_crash_blocks_a_plain_second_run_and_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "final_check.json"
            run = lambda *extra: mock.patch("sys.argv", ["final_check", "--open-locked-mice", *extra])  # noqa: E731
            with mock.patch.object(F, "OUT_JSON", path), mock.patch.object(F, "frozen_commit", return_value="abc"), \
                    mock.patch.object(F, "load_real", side_effect=OSError("network")) as load:
                with run(), self.assertRaises(OSError):
                    F.main()
                with run(), self.assertRaises(SystemExit):
                    F.main()
                self.assertEqual(load.call_count, 1)
                with run("--resume", "network error"), self.assertRaises(OSError):
                    F.main()
                state = json.loads(path.read_text())
                self.assertEqual([a["resume_reason"] for a in state["attempts"]], [None, "network error"])
                self.assertIn("network", state["attempts"][0]["error"])
                path.write_text(json.dumps({"status": "done"}))
                with run("--resume", "again"), self.assertRaises(SystemExit):
                    F.main()
                self.assertEqual(load.call_count, 2)

    def test_uncommitted_code_is_refused(self) -> None:
        with mock.patch.object(F.subprocess, "run", return_value=mock.Mock(stdout=" M simfactory/spikes.py\n")):
            with self.assertRaises(RuntimeError):
                F.frozen_commit()


if __name__ == "__main__":
    unittest.main()
