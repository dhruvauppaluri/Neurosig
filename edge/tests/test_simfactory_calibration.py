from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from edge.simfactory.calibration.compare import compare_validation
from edge.simfactory.calibration.extract import isi_stats, waveform_features
from edge.simfactory.calibration.fit import fit_from_sessions
from edge.simfactory.calibration.io_util import alf_filename_matches
from edge.simfactory.calibration.regions import coarse_region
from edge.simfactory.calibration.shrink import shrink_mean
from edge.simfactory.calibration.split import (
    LOCKED_REGIONS_NOTE,
    annotate_manifest_with_loaded_sessions,
    assign_subject_splits,
    build_split_manifest,
)
from edge.simfactory.config import FactoryConfig
from edge.simfactory.generate import generate_session
from edge.simfactory.priors import load_priors, placeholder_priors

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_COPIES = (
    ROOT / ".neurosig-bf-2" / "calibration" / "split_manifest.json",
    ROOT / "edge" / "simfactory" / "fixtures" / "calibration_split_manifest.json",
)


def _unit(region: str, rate: float, insertion: str, subject: str) -> dict:
    return {
        "region": region,
        "firing_rate_hz": rate,
        "amplitude_uv": 80.0,
        "refractory_ms_est": 1.8,
        "burst_fraction": 0.2,
        "cv": 1.1,
        "wave_peak_to_trough_s": 0.00045,
        "wave_asymmetry": 0.1,
        "insertion_id": insertion,
        "subject_id": subject,
    }


def _session(insertion: str, subject: str, region: str, rate: float) -> dict:
    return {
        "record": {
            "insertion_id": insertion,
            "subject_id": subject,
            "session_id": insertion,
            "source": "fixture",
        },
        "units": [_unit(region, rate, insertion, subject) for _ in range(6)],
        "noise": {"noise_uv": 9.0, "dead_channel_fraction": 0.01, "noisy_channel_fraction": 0.04},
        "drift": {"drift_um_per_s": 1.5, "drift_span_um": 20.0},
        "behavior": {
            "trial_duration_s": 1.4,
            "stimulus_onset_s": 0.3,
            "choice_delay_s": 0.5,
            "lick_rate_hz": 2.0,
        },
        "correlation": {"median_corr": 0.05},
        "regions": [region],
        "exclusion": {"mua_or_unlabeled": 0, "too_few_spikes": 0, "kept": 6},
    }


class SplitTests(unittest.TestCase):
    def test_split_is_by_subject_and_has_three_buckets(self) -> None:
        subjects = [f"mouse-{i}" for i in range(10)]
        assignment = assign_subject_splits(subjects, seed=7)
        self.assertEqual(set(assignment), set(subjects))
        self.assertEqual(set(assignment.values()), {"calibration", "validation", "locked_test"})
        records = [
            {
                "subject_id": subject,
                "insertion_id": f"{subject}-ins",
                "session_id": f"{subject}-ses",
            }
            for subject in subjects
        ]
        manifest = build_split_manifest(records, assignment)
        cal = {row["subject_id"] for row in manifest["calibration"]}
        val = {row["subject_id"] for row in manifest["validation"]}
        locked = {row["subject_id"] for row in manifest["locked_test"]}
        self.assertFalse(cal & val)
        self.assertFalse(cal & locked)
        self.assertFalse(val & locked)


class AlfMatchTests(unittest.TestCase):
    def test_uuid_suffixed_alf_names_match(self) -> None:
        self.assertTrue(
            alf_filename_matches(
                "spikes.times.7f5700dd-b9ab-445a-936b-2a91c1b17ecc.npy",
                "spikes.times.npy",
            )
        )
        self.assertTrue(
            alf_filename_matches(
                "clusters.metrics.e19fd099-1ab5-4a17-9270-f7b7e81d129d.pqt",
                "clusters.metrics.pqt",
            )
        )
        self.assertTrue(alf_filename_matches("spikes.times.npy", "spikes.times.npy"))
        self.assertFalse(alf_filename_matches("spikes.clusters.abc.npy", "spikes.times.npy"))
        self.assertFalse(alf_filename_matches("spikes.times.npy.bak", "spikes.times.npy"))


class RegionTests(unittest.TestCase):
    def test_laminar_suffix_does_not_collapse_ca1(self) -> None:
        self.assertEqual(coarse_region("VISp5"), "VISp")
        self.assertEqual(coarse_region("CA1"), "CA1")
        self.assertEqual(coarse_region("CA3"), "CA3")


class ExtractTests(unittest.TestCase):
    def test_isi_and_waveform_features_are_finite(self) -> None:
        times = np.cumsum(np.full(50, 0.02))
        stats = isi_stats(times)
        self.assertGreater(stats["n_isi"], 10)
        self.assertIsNotNone(stats["cv"])
        wave = np.concatenate([np.linspace(0, -1, 20), np.linspace(-1, 0.3, 20), np.linspace(0.3, 0, 20)])
        features = waveform_features(wave)
        self.assertIsNotNone(features["peak_to_trough_s"])


class ShrinkageTests(unittest.TestCase):
    def test_sparse_region_moves_toward_global_mean(self) -> None:
        result = shrink_mean([20.0], [2.0, 2.0, 2.0, 2.0], kappa=8.0)
        self.assertGreater(result["shrunk_mean"], 2.0)
        self.assertLess(result["shrunk_mean"], 20.0)
        self.assertEqual(result["effective_n"], 1.0)


class FitGuardTests(unittest.TestCase):
    def test_fit_uses_calibration_only_and_refuses_locked_sessions(self) -> None:
        records = []
        assignment = {}
        sessions = []
        for i, split in enumerate(["calibration"] * 4 + ["validation"] * 2 + ["locked_test"] * 2):
            subject = f"m{i}"
            insertion = f"ins{i}"
            assignment[subject] = split
            records.append({"subject_id": subject, "insertion_id": insertion, "session_id": insertion})
            sessions.append(_session(insertion, subject, "VISp", 4.0 + i))
        manifest = build_split_manifest(records, assignment)
        cal_sessions = [session for session in sessions if assignment[session["record"]["subject_id"]] == "calibration"]
        table, report = fit_from_sessions(cal_sessions, manifest)
        self.assertEqual(table.status, "fitted")
        self.assertEqual(report["n_units"], 24)
        locked_session = sessions[-1]
        with self.assertRaises(RuntimeError):
            fit_from_sessions(cal_sessions + [locked_session], manifest)

    def test_fitted_priors_round_trip_and_generate(self) -> None:
        records = []
        assignment = {}
        sessions = []
        for i, split in enumerate(["calibration"] * 4 + ["validation"] * 2 + ["locked_test"] * 2):
            subject = f"m{i}"
            insertion = f"ins{i}"
            assignment[subject] = split
            records.append({"subject_id": subject, "insertion_id": insertion, "session_id": insertion})
            sessions.append(_session(insertion, subject, "CA1", 3.0))
        manifest = build_split_manifest(records, assignment)
        cal_sessions = [session for session in sessions if assignment[session["record"]["subject_id"]] == "calibration"]
        table, _ = fit_from_sessions(cal_sessions, manifest)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "priors.json"
            path.write_text(json.dumps(table.to_dict()))
            loaded = load_priors(path)
            self.assertEqual(loaded.status, "fitted")
            session = generate_session(
                FactoryConfig(duration_s=0.2, n_channels=32, n_neurons=5, priors_path=str(path)),
                3,
            )
            self.assertEqual(session.calibration_status, "fitted")
            self.assertTrue(all(neuron.prior_status == "fitted" for neuron in session.neurons))

    def test_placeholder_default_still_placeholder(self) -> None:
        table = placeholder_priors()
        self.assertEqual(table.status, "placeholder")
        session = generate_session(FactoryConfig(duration_s=0.15, n_channels=32, n_neurons=4), 1)
        self.assertEqual(session.calibration_status, "placeholder")


class ValidationCompositionTests(unittest.TestCase):
    def test_unmatched_validation_region_stays_in_synthetic_composition(self) -> None:
        records = []
        assignment = {}
        sessions = []
        for i, split in enumerate(["calibration"] * 4 + ["validation"] * 2 + ["locked_test"] * 2):
            subject = f"m{i}"
            insertion = f"ins{i}"
            assignment[subject] = split
            records.append({"subject_id": subject, "insertion_id": insertion, "session_id": insertion})
            sessions.append(_session(insertion, subject, "VISp", 4.0))
        manifest = build_split_manifest(records, assignment)
        cal_sessions = [session for session in sessions if assignment[session["record"]["subject_id"]] == "calibration"]
        table, _ = fit_from_sessions(cal_sessions, manifest)
        self.assertNotIn("ND", table.regions)
        validation = _session("ins4", "m4", "VISp", 3.0)
        validation["units"] = [_unit("ND", 2.5, "ins4", "m4") for _ in range(8)]
        validation["regions"] = ["ND"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "priors.json"
            path.write_text(json.dumps(table.to_dict()))
            comparison = compare_validation([validation], manifest, table, str(path), seed=21)
        self.assertEqual(comparison["n_validation_sessions_compared"], 1)
        row = comparison["comparisons"][0]
        self.assertIn("ND", row["synthetic_region_weights"])
        self.assertEqual(row["synthetic_region_weights"]["ND"], 8.0)
        self.assertEqual(row["matched_region_weights"], {})
        self.assertEqual(row["unmatched_validation_regions"]["ND"], 8)
        self.assertAlmostEqual(row["fallback_share"], 1.0)
        self.assertEqual(row["synthetic_regions"], [table.global_fallback_region])


class ManifestContentsTests(unittest.TestCase):
    def test_loaded_calibration_and_validation_rows_receive_regions_and_exclusions(self) -> None:
        records = []
        assignment = {}
        sessions = []
        for i, split in enumerate(["calibration"] * 4 + ["validation"] * 2 + ["locked_test"] * 2):
            subject = f"m{i}"
            insertion = f"ins{i}"
            assignment[subject] = split
            records.append({"subject_id": subject, "insertion_id": insertion, "session_id": insertion})
            sessions.append(_session(insertion, subject, "CA1", 3.0))
        manifest = build_split_manifest(records, assignment)
        loaded = [
            session
            for session in sessions
            if assignment[session["record"]["subject_id"]] != "locked_test"
        ]
        annotated = annotate_manifest_with_loaded_sessions(manifest, loaded)
        for split in ("calibration", "validation"):
            for row in annotated[split]:
                self.assertIn("regions", row)
                self.assertIn("exclusion", row)
                self.assertEqual(row["regions"], ["CA1"])
                self.assertEqual(row["exclusion"]["kept"], 6)
        for row in annotated["locked_test"]:
            self.assertEqual(row["regions_and_exclusions_note"], LOCKED_REGIONS_NOTE)
            self.assertIsNone(row["regions"])
            self.assertIsNone(row["exclusion"])

    def test_committed_manifests_record_regions_and_exclusion_reasons(self) -> None:
        payloads = [json.loads(path.read_text()) for path in MANIFEST_COPIES]
        self.assertEqual(payloads[0], payloads[1])
        manifest = payloads[0]
        for split in ("calibration", "validation"):
            self.assertTrue(manifest[split])
            for row in manifest[split]:
                self.assertIn("regions", row, msg=row.get("insertion_id"))
                self.assertIn("exclusion", row, msg=row.get("insertion_id"))
                self.assertIsNotNone(row["exclusion"], msg=row.get("insertion_id"))
        for row in manifest["locked_test"]:
            self.assertEqual(row.get("regions_and_exclusions_note"), LOCKED_REGIONS_NOTE)
            self.assertIsNone(row.get("regions"))
            self.assertIsNone(row.get("exclusion"))


if __name__ == "__main__":
    unittest.main()
