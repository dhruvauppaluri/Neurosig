"""Sessions whose content is locked, and the recorder of their processor-independent fingerprints.

The three checksum fixtures were recorded on one processor type and only match there. ``fixtures/session_fingerprints.json``
holds fingerprints of the same sessions. Recording refuses to write unless every session still matches its original
checksum bit for bit, so the fingerprints describe the originally recorded sessions:

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.tests.fingerprints
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

from simfactory.config import BehaviorConfig, FactoryConfig, ProbeConfig
from simfactory.contracts import VirtualSession
from simfactory.generate import generate_session
from simfactory.store import _array_digest, session_fingerprint, trace_digest, truth_arrays, truth_digest

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FINGERPRINTS = FIXTURES / "session_fingerprints.json"


def footprint_sessions() -> dict[str, dict[str, Any]]:
    record = json.loads((FIXTURES / "footprint_baseline_checksums.json").read_text())
    return {key: entry for key, entry in record.items() if isinstance(entry, dict)}


def motor_sessions() -> dict[str, dict[str, Any]]:
    return json.loads((FIXTURES / "motor_identity_before.json").read_text())


def frozen_sessions() -> dict[str, dict[str, Any]]:
    return json.loads((FIXTURES / "frozen_priors_checksums.json").read_text())


def build(group: str, key: str) -> VirtualSession:
    if group == "footprint":
        entry = footprint_sessions()[key]
        return generate_session(FactoryConfig(duration_s=entry["duration_s"], priors=key.split("/")[0],
                                              probe=ProbeConfig(kind=entry["probe"])), entry["seed"])
    if group == "motor":
        priors, mode, seed = key.split("/")
        return generate_session(FactoryConfig(duration_s=10.0, probe=ProbeConfig(kind="np1_32"),
                                              behavior=BehaviorConfig(mode=mode), priors=priors), int(seed))
    priors, probe = key.split("/")
    return generate_session(FactoryConfig(duration_s=4.0, priors=priors, probe=ProbeConfig(kind=probe)), 7)


def matches_checksums(group: str, key: str, session: VirtualSession) -> bool:
    if group == "footprint":
        entry = footprint_sessions()[key]
        return (truth_digest(session), trace_digest(session)) == (entry["truth_sha256"], entry["trace_sha256"])
    if group == "motor":
        entry = motor_sessions()[key]
        arrays = {name: _array_digest(values) for name, values in truth_arrays(session).items()}
        return arrays == entry["arrays"] and trace_digest(session) == entry["trace"]
    return {"truth": truth_digest(session), "trace": trace_digest(session)} == frozen_sessions()[key]


def expected(group: str) -> dict[str, dict[str, Any]]:
    """Fingerprints of one group, keyed like its checksum fixture."""
    record = json.loads(FINGERPRINTS.read_text())
    return {key.split(":", 1)[1]: value for key, value in record.items() if key.startswith(f"{group}:")}


def _record(job: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    session = build(*job)
    if not matches_checksums(*job, session):
        raise SystemExit(f"{job}: does not match its recorded checksum here; nothing written")
    return ":".join(job), session_fingerprint(session)


def main() -> None:
    jobs = [("footprint", k) for k in footprint_sessions()] + [("motor", k) for k in motor_sessions()] + [
        ("frozen", k) for k in frozen_sessions()]
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(_record, jobs))
    FINGERPRINTS.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"{len(out)} sessions match their checksums; wrote {FINGERPRINTS}")


if __name__ == "__main__":
    main()
