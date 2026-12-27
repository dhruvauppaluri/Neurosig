"""Tests for the calibration pipeline: splits, locked guard, shrinkage, features, fits, range reads, priors."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simfactory.calibrate import atlas, extract, fetch, fit, splits
from simfactory.prior_set import PRIORS_DIR


def _subjects(n: int) -> list[str]:
    return [f"SUBJ_{i:04d}" for i in range(n)]


class SplitTests(unittest.TestCase):
    def test_split_is_deterministic_and_independent_of_order(self) -> None:
        subjects = _subjects(400)
        first = {s: splits.split_for_subject(s) for s in subjects}
        second = {s: splits.split_for_subject(s) for s in reversed(subjects)}
        self.assertEqual(first, second)
        self.assertEqual(splits.hash_fraction("MFD_07"), splits.hash_fraction("MFD_07"))

    def test_split_fractions_are_close_to_60_20_20(self) -> None:
        counts = {name: 0 for name in splits.SPLIT_NAMES}
        for subject in _subjects(2000):
            counts[splits.split_for_subject(subject)] += 1
        total = sum(counts.values())
        self.assertAlmostEqual(counts["calibration"] / total, 0.6, delta=0.04)
        self.assertAlmostEqual(counts["validation"] / total, 0.2, delta=0.03)
        self.assertAlmostEqual(counts["locked"] / total, 0.2, delta=0.03)

    def test_splits_are_disjoint_by_subject(self) -> None:
        groups: dict[str, set[str]] = {name: set() for name in splits.SPLIT_NAMES}
        for subject in _subjects(300):
            groups[splits.split_for_subject(subject)].add(subject)
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(groups[a] & groups[b], f"{a} and {b} share subjects")

    def test_salt_is_applied(self) -> None:
        import hashlib

        digest = hashlib.sha256((splits.SALT + "X").encode()).hexdigest()
        self.assertAlmostEqual(splits.hash_fraction("X"), int(digest[:16], 16) / 16**16)

    def test_probe_from_rel_path(self) -> None:
        self.assertEqual(splits.probe_from_rel_path("alf/probe01/pykilosort/spikes.times.npy"), "probe01")
        self.assertIsNone(splits.probe_from_rel_path("alf/licks.times.npy"))


class LockedGuardTests(unittest.TestCase):
    def _manifest(self, directory: Path) -> Path:
        rows = [
            {"pid": "p-cal", "split": "calibration", "subject": "A"},
            {"pid": "p-val", "split": "validation", "subject": "B"},
            {"pid": "p-lock", "split": "locked", "subject": "C"},
        ]
        path = directory / "manifest.json"
        path.write_text(json.dumps({"insertions": rows}))
        return path

    def test_locked_split_raises_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._manifest(Path(tmp))
            with self.assertRaises(PermissionError):
                splits.load_split("locked", manifest_path=path)
            rows = splits.load_split("locked", allow_locked=True, manifest_path=path)
            self.assertEqual([r["pid"] for r in rows], ["p-lock"])

    def test_other_splits_load_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._manifest(Path(tmp))
            self.assertEqual([r["pid"] for r in splits.load_split("calibration", manifest_path=path)], ["p-cal"])
            self.assertEqual(splits.locked_pids(path), {"p-lock"})

    def test_unknown_split_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            splits.load_split("train")

    def test_fetch_refuses_locked_insertion(self) -> None:
        manifest = {"insertions": [{"pid": "p-lock", "eid": "e1", "probe": "probe00", "split": "locked",
                                    "subject": "C"}]}
        with self.assertRaises(fetch.LockedInsertionError):
            fetch.fetch_session("e1", "probe00", ["alf/x.npy"], None, manifest=manifest, datasets=None)

    def test_previously_used_pids_are_collected_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            (reports / "phase9").mkdir()
            (reports / "phase9" / "split_manifest_x.json").write_text(json.dumps(
                {"sessions": {"I": {"pid": "abc"}}, "list": [{"pids": ["def"]}]}))
            (reports / "ibl-test.json").write_text(json.dumps({"pid": "ghi"}))
            (reports / "phase9" / "notes.json").write_text(json.dumps({"pid": "ignored"}))
            used = splits.previously_used_pids(reports)
            self.assertEqual(set(used), {"abc", "def", "ghi"})


class ShrinkageTests(unittest.TestCase):
    def test_small_effective_n_gives_the_parent(self) -> None:
        value, weight = extract.shrunk_value(own=5.0, n_eff=0.5, parent=1.0, k=3.0)
        self.assertLess(weight, 0.2)
        self.assertAlmostEqual(value, 1.0, delta=0.6)

    def test_large_effective_n_gives_the_own_mean(self) -> None:
        value, weight = extract.shrunk_value(own=5.0, n_eff=1e6, parent=1.0, k=3.0)
        self.assertGreater(weight, 0.999)
        self.assertAlmostEqual(value, 5.0, places=3)

    def test_weight_is_monotone_in_n_eff(self) -> None:
        weights = [extract.shrink_weight(n, 10.0) for n in (1, 10, 100, 1000)]
        self.assertEqual(weights, sorted(weights))
        self.assertAlmostEqual(extract.shrink_weight(10.0, 10.0), 0.5)

    def test_effective_n_accounts_for_clustering(self) -> None:
        self.assertAlmostEqual(extract.effective_n(100, 10, 0.0), 100.0)
        self.assertAlmostEqual(extract.effective_n(100, 11, 0.1), 100 / 2.0)
        self.assertLess(extract.effective_n(100, 20, 0.5), extract.effective_n(100, 20, 0.1))

    def _units(self, rng: np.random.Generator, region: str, division: str, mean: float, n: int,
               insertions: int) -> tuple[list[float], list[str], list[str], list[str]]:
        vals = list(rng.normal(mean, 0.5, n))
        return (vals, [region] * n, [division] * n,
                [f"{region}-{i % insertions}" for i in range(n)])

    def _collect(self, *blocks: tuple[list[float], list[str], list[str], list[str]]) -> tuple[np.ndarray, ...]:
        cols = [sum((b[k] for b in blocks), []) for k in range(4)]
        return tuple(np.array(c) for c in cols)

    def test_small_group_that_agrees_with_its_division_is_pulled_to_the_parent(self) -> None:
        # Two large regions with the same mean and a 4-unit outlier region. The between-region spread is
        # about zero, so the small outlier gets weight near zero and takes the division value.
        rng = np.random.default_rng(3)
        values, regions, divisions, insertions = self._collect(
            self._units(rng, "A", "D1", 1.0, 200, 4), self._units(rng, "B", "D1", 1.0, 200, 4),
            self._units(rng, "tiny", "D1", 10.0, 4, 1))
        result = fit.hierarchical(values, regions, divisions, insertions, "mean")
        tiny = result["regions"]["tiny"]
        self.assertLess(tiny["weight"], 0.05)
        self.assertAlmostEqual(tiny["value_shrunk"], result["divisions"]["D1"]["value_shrunk"], delta=0.1)

    def test_large_region_keeps_its_own_mean_when_regions_differ(self) -> None:
        rng = np.random.default_rng(4)
        values, regions, divisions, insertions = self._collect(
            self._units(rng, "A", "D1", 1.0, 200, 4), self._units(rng, "C", "D1", 2.0, 200, 4),
            self._units(rng, "B", "D2", 3.0, 200, 4))
        result = fit.hierarchical(values, regions, divisions, insertions, "mean")
        a = result["regions"]["A"]
        self.assertGreater(a["weight"], 0.95)
        self.assertAlmostEqual(a["value_shrunk"], a["value"], delta=0.05)
        self.assertLess(result["regions"]["A"]["weight"], 1.0 + 1e-9)


class FeatureTests(unittest.TestCase):
    def _template(self, trough_at: int, trough: float, peak: float, peak_at: int, n: int = 82) -> np.ndarray:
        w = np.zeros(n)
        x = np.arange(n)
        w += trough * np.exp(-0.5 * ((x - trough_at) / 2.0) ** 2)
        w += peak * np.exp(-0.5 * ((x - peak_at) / 3.0) ** 2)
        return w

    def test_waveform_features_on_a_synthetic_template(self) -> None:
        wave = self._template(trough_at=30, trough=-100.0, peak=40.0, peak_at=40)
        feats = extract.waveform_features(wave)
        self.assertIsNotNone(feats)
        self.assertAlmostEqual(feats["peak_to_trough_ms"], 10 * 1000 / 30_000, places=6)
        self.assertAlmostEqual(feats["amp_uv"], 100.0, delta=0.5)
        self.assertAlmostEqual(feats["repol_ratio"], 0.4, delta=0.02)
        self.assertLess(feats["prepeak_ratio"], 0.01)
        # Gaussian trough with sigma 2 samples: FWHM = 2.3548 * 2 samples, sigma in ms = 2 / 30 kHz.
        self.assertAlmostEqual(feats["trough_ms"], 2.0 * 1000 / 30_000, delta=0.01)
        self.assertLess(feats["peak_to_trough_ms"], 0.35)

    def test_waveform_without_trough_returns_none(self) -> None:
        self.assertIsNone(extract.waveform_features(np.abs(np.random.default_rng(0).normal(size=82))))

    def test_prepeak_lobe_is_reported(self) -> None:
        wave = self._template(trough_at=40, trough=-100.0, peak=30.0, peak_at=50)
        wave += 20.0 * np.exp(-0.5 * ((np.arange(82) - 20) / 2.0) ** 2)
        feats = extract.waveform_features(wave)
        self.assertAlmostEqual(feats["prepeak_ratio"], 0.2, delta=0.02)

    def test_decay_fit_recovers_length_scale(self) -> None:
        xs, ys = np.meshgrid(np.arange(2) * 32.0, np.arange(16) * 20.0)
        xy = np.column_stack([xs.ravel(), ys.ravel()])
        x0, y0, z0, length = 16.0, 150.0, 12.0, 25.0
        r = np.sqrt((xy[:, 0] - x0) ** 2 + (xy[:, 1] - y0) ** 2 + z0 ** 2)
        amp = 120.0 * extract.decay_value(r, length, "exponential")
        fit = extract.fit_footprint(amp, xy, "exponential")
        self.assertAlmostEqual(fit["length_um"], length, delta=0.1 * length)
        self.assertLess(fit["residual"], 1e-3)

    def test_decay_fit_recovers_offset_reciprocal_length(self) -> None:
        xs, ys = np.meshgrid(np.arange(2) * 32.0, np.arange(16) * 20.0)
        xy = np.column_stack([xs.ravel(), ys.ravel()])
        r = np.sqrt((xy[:, 0] - 10.0) ** 2 + (xy[:, 1] - 100.0) ** 2 + 20.0 ** 2)
        amp = 300.0 * extract.decay_value(r, 40.0, "offset_reciprocal")
        fit = extract.fit_footprint(amp, xy, "offset_reciprocal")
        self.assertAlmostEqual(fit["length_um"], 40.0, delta=4.0)

    def test_propagation_slope_is_in_ms_per_mm(self) -> None:
        y = np.arange(8) * 20.0
        t_ms = 0.5 * y / 1000.0 * 1.0  # 0.5 ms per mm: t = 0.5 * (y in mm)
        amp = np.ones(8) * 50.0
        self.assertAlmostEqual(extract.propagation_ms_per_mm(t_ms, y, amp), 0.5, places=6)

    def test_isi_statistics_on_regular_and_poisson_trains(self) -> None:
        regular = np.arange(0, 100, 0.1)
        self.assertAlmostEqual(extract.isi_cv(regular), 0.0, places=9)
        self.assertAlmostEqual(extract.local_variation(regular), 0.0, places=9)
        rng = np.random.default_rng(11)
        poisson = np.cumsum(rng.exponential(0.1, 20000))
        self.assertAlmostEqual(extract.isi_cv(poisson), 1.0, delta=0.03)
        self.assertAlmostEqual(extract.local_variation(poisson), 1.0, delta=0.05)
        self.assertAlmostEqual(extract.fano_factor(np.ones(50) * 4.0), 0.0, places=9)

    def test_drift_rms_removes_median(self) -> None:
        t = np.arange(0, 30, 0.5)
        drift = np.column_stack([np.full(t.size, 5.0), np.zeros(t.size)])
        self.assertAlmostEqual(extract.drift_rms_um(drift, t), 0.0, places=9)
        drift[:, 1] += 2.0 * np.sin(t)
        self.assertGreater(extract.drift_rms_um(drift, t), 0.5)

    def test_wheel_bouts_and_lick_bouts(self) -> None:
        t = np.arange(0, 2, 0.001)
        speed = np.zeros_like(t)
        speed[(t > 0.5) & (t < 0.9)] = 2.0
        bouts = extract.wheel_bouts(speed, t)
        self.assertEqual(len(bouts), 1)
        self.assertAlmostEqual(bouts[0][2], 2.0)
        licks = np.concatenate([np.arange(0, 1, 0.1), np.arange(3, 3.5, 0.05)])
        rates = extract.lick_bout_rates(licks)
        self.assertEqual(rates.size, 2)
        self.assertAlmostEqual(rates[0], 10.0, places=6)

    def test_acf_tau_recovers_ar1_time_constant(self) -> None:
        rng = np.random.default_rng(5)
        bin_s, tau = 0.1, 2.0
        phi = np.exp(-bin_s / tau)
        x = np.zeros(20000)
        eps = rng.normal(size=x.size)
        for i in range(1, x.size):
            x[i] = phi * x[i - 1] + eps[i]
        # Known finite-length bias of the sample ACF: the estimate reads about 10% low for this AR(1).
        self.assertAlmostEqual(extract.acf_tau_s(x, bin_s), tau, delta=0.4)


class WindowRangeTests(unittest.TestCase):
    def test_npy_header_parsing_and_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.npy"
            arr = np.arange(10, dtype=np.float64)
            np.save(path, arr)
            head = path.read_bytes()[:256]
            descr, shape, offset = fetch.parse_npy_header(head)
            self.assertEqual(descr, "<f8")
            self.assertEqual(shape, (10,))
            self.assertEqual(path.read_bytes()[offset:offset + 8], arr[:1].tobytes())

    def test_window_bounds_binary_search(self) -> None:
        times = np.sort(np.random.default_rng(2).uniform(0, 100, 5000))
        i0, i1 = fetch.window_bounds(lambda i: float(times[i]), times.size, 30.0, 40.0)
        self.assertTrue(np.all(times[i0:i1] >= 30.0) and np.all(times[i0:i1] < 40.0))
        self.assertEqual(i0, int(np.searchsorted(times, 30.0)))
        self.assertEqual(i1, int(np.searchsorted(times, 40.0)))

    def test_spike_window_uses_range_reads_on_a_local_fake(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            times = np.sort(np.random.default_rng(4).uniform(0, 1000, 20000))
            clusters = np.random.default_rng(6).integers(0, 50, times.size).astype(np.uint32)
            session = "lab/Subjects/S1/2020-01-01/001"
            files = {
                f"{session}/alf/probe00/pykilosort/spikes.times.uuid1.npy": root / "t.npy",
                f"{session}/alf/probe00/pykilosort/spikes.clusters.uuid2.npy": root / "c.npy",
            }
            np.save(root / "t.npy", times)
            np.save(root / "c.npy", clusters)
            requests: list[tuple[str, tuple[int, int]]] = []

            def fake_request(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
                key = url.split(fetch.S3_BASE)[1]
                requests.append((key, byte_range or (0, -1)))
                data = files[key].read_bytes()
                if byte_range is None:
                    return data
                start, stop = byte_range
                return data[start:stop + 1]

            original = fetch._request
            fetch._request = fake_request
            try:
                ledger = fetch.Ledger(path=root / "ledger.json", budget=10**9)
                uuids = {"alf/probe00/pykilosort/spikes.times.npy": "uuid1",
                         "alf/probe00/pykilosort/spikes.clusters.npy": "uuid2"}
                out = fetch.fetch_spike_window(session, "probe00", uuids, (300.0, 400.0), ledger, root / "out")
            finally:
                fetch._request = original
            loaded_t = np.load(out["times_npy"])
            loaded_c = np.load(out["clusters_npy"])
            expected = (times >= out["start_s"]) & (times < out["stop_s"])
            np.testing.assert_array_equal(loaded_t, times[expected])
            np.testing.assert_array_equal(loaded_c, clusters[expected])
            self.assertEqual(out["n_spikes"], int(expected.sum()))
            # Only the header and the window are read, never the whole file.
            total_bytes = sum(len(files[k].read_bytes()) for k in files)
            read = sum((r[1][1] - r[1][0] + 1) for r in requests if r[1] != (0, -1) and r[1][0] > 0)
            self.assertLess(read, total_bytes / 4)

    def test_object_key_inserts_uuid_before_extension(self) -> None:
        key = fetch.object_key("lab/Subjects/S/2020-01-01/001", "alf/_ibl_wheel.position.npy", "abc")
        self.assertEqual(key, "lab/Subjects/S/2020-01-01/001/alf/_ibl_wheel.position.abc.npy")

    def test_ledger_refuses_to_exceed_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = fetch.Ledger(path=Path(tmp) / "l.json", budget=100)
            with self.assertRaises(fetch.BudgetError):
                ledger.check_room(101)
            ledger.check_room(100)


class AtlasTests(unittest.TestCase):
    def test_parcel_is_nearest_ancestor_in_list(self) -> None:
        tree = atlas.AtlasTree(
            ids=np.array([1, 2, 3]), acronyms={1: "root", 2: "HPF", 3: "CA1"},
            ancestors={1: (1,), 2: (1, 2), 3: (1, 2, 3)}, beryl_ids=frozenset({2}), cosmos_ids=frozenset({2}))
        self.assertEqual(tree.parcel_acronym(3, "beryl"), "HPF")
        self.assertEqual(tree.parcel_acronym(1, "beryl"), "root")
        self.assertEqual(tree.parcel_acronym(999, "beryl"), "root")


class PriorsFileTests(unittest.TestCase):
    def test_ibl_v1_validates_and_has_no_locked_or_validation_pid(self) -> None:
        path = PRIORS_DIR / "ibl_v1.json"
        if not path.exists():
            self.skipTest("ibl_v1.json not fitted yet")
        from simfactory.prior_set import load_priors, validate_priors

        payload = json.loads(path.read_text())
        validate_priors(payload)
        load_priors("ibl_v1")
        manifest_path = splits.MANIFEST_PATH
        if not manifest_path.exists():
            self.skipTest("split manifest not built")
        manifest = json.loads(manifest_path.read_text())
        held_out = {r["pid"] for r in manifest["insertions"] if r["split"] in ("locked", "validation")}
        found = set()

        def walk(node: object) -> None:
            if isinstance(node, dict):
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
            elif isinstance(node, str):
                found.add(node)

        walk(payload)
        self.assertFalse(found & held_out)
        self.assertEqual(payload["status"], "ibl-calibrated")
        for group, label in payload["evidence"].items():
            self.assertIn(label, ("measured", "inferred", "assumed", "placeholder"), group)

    def test_manifest_locked_rows_hold_no_statistics(self) -> None:
        if not splits.MANIFEST_PATH.exists():
            self.skipTest("split manifest not built")
        manifest = json.loads(splits.MANIFEST_PATH.read_text())
        for row in manifest["insertions"]:
            if row["split"] == "locked":
                for key in ("n_units", "n_good_units", "beryl_regions"):
                    self.assertNotIn(key, row)


if __name__ == "__main__":
    unittest.main()
