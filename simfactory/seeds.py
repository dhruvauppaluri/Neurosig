"""Named, independent random streams derived from one integer seed.

Every stream is keyed by a path such as ``("noise", "block", 12)``. Hashing the
path (instead of spawning in call order) means that adding a stream, or drawing
more numbers from one, never changes another. ``overrides`` replaces the root
seed of a single top-level stream: overriding ``noise`` changes the noise and
nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from collections.abc import Mapping

import numpy as np

STREAMS = (
    "animal",      # session-level gains, region choice
    "probe",       # trajectory choice and jitter
    "neurons",     # positions, classes, rates, tuning, loadings, template shapes
    "latent",      # latent state process noise
    "behavior",    # trials, wheel, licks, pupil
    "spikes",      # point-process draws
    "waveforms",   # per-spike amplitude jitter
    "hash",        # unresolved background units
    "noise",       # correlated Gaussian noise
    "channels",    # gain, offset, dead and noisy channel assignment
    "artifacts",   # common-mode artifact times and shapes
    "drift",       # probe motion
)


@dataclass(frozen=True)
class SeedTree:
    seed: int
    overrides: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.overrides) - set(STREAMS)
        if unknown:
            raise ValueError(f"unknown seed streams {sorted(unknown)}; choose from {STREAMS}")

    def entropy(self, stream: str, *path: str | int) -> int:
        if stream not in STREAMS:
            raise ValueError(f"unknown seed stream {stream!r}")
        root = int(self.overrides.get(stream, self.seed))
        key = "/".join([str(root), stream, *(str(part) for part in path)])
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "little")

    def rng(self, stream: str, *path: str | int) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self.entropy(stream, *path)))

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": int(self.seed),
            "overrides": {k: int(v) for k, v in sorted(self.overrides.items())},
            "derivation": "PCG64(sha256('<root>/<stream>/<path>')[:16] little-endian)",
            "stream_entropy": {name: str(self.entropy(name)) for name in STREAMS},
        }
