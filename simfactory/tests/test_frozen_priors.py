"""Sessions of the fitted priors must not change. A new model needs a new priors name, not a new checksum here.

``ibl_v2`` was recorded with the code of its final check and again after ``ibl_v3`` was added; both agreed.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from simfactory.config import FactoryConfig
from simfactory.generate import generate_session
from simfactory.prior_set import load_priors
from simfactory.store import trace_digest, truth_digest

CHECKSUMS = Path(__file__).resolve().parent / "fixtures" / "frozen_priors_checksums.json"


class FrozenPriorsTests(unittest.TestCase):
    def test_sessions_match_the_recorded_checksums(self) -> None:
        for key, expected in json.loads(CHECKSUMS.read_text()).items():
            with self.subTest(key):
                name, probe = key.split("/")
                session = generate_session(FactoryConfig(duration_s=4.0, priors=name).with_updates({"probe.kind": probe}), 7,
                                           priors=load_priors(name))
                self.assertEqual({"truth": truth_digest(session), "trace": trace_digest(session)}, expected)


if __name__ == "__main__":
    unittest.main()
