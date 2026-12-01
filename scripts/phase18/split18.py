"""Phase 18 split + rule (metadata only; run once, before any Phase 18 training).

New locked set: 6 FC mice + 16 two-session VBN mice drawn (seeded) from the Phase 17 PRETRAIN pool. No Phase 18 model will
train on them and no evaluation of them exists. The Phase 17 locked mice (already used) move into Phase 18 pretraining.
Dev = Phase 17 dev (tuning only). Held-out Gabor positions are a fixed lattice rule (not data-derived).
Writes reports/phase18/sets18.json and reports/phase18/rule18.json; refuses if either exists.
"""
import collections, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/phase18"; SETS = OUT / "sets18.json"; RULE = OUT / "rule18.json"
SEED = 20271201
GRID = [-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0]


def heldout_positions():
    """27 of 81 positions: (i + 2j) mod 3 == 0 on the 9x9 grid -> every held-out position has seen neighbours on all sides."""
    return sorted(f"{x}_{y}" for i, x in enumerate(GRID) for j, y in enumerate(GRID) if (i + 2 * j) % 3 == 0)


def main():
    if SETS.exists() or RULE.exists():
        raise SystemExit("phase 18 split/rule already written")
    s17 = json.loads((ROOT / "reports/phase17/sets17.json").read_text())
    mouse = s17["mouse"]
    by = collections.defaultdict(list)
    for s in s17["pretrain"]:
        by[mouse[s]].append(s)
    fc = sorted(m for m in by if m.startswith("fc:"))
    vbn2 = sorted(m for m in by if m.startswith("vbn:") and len(by[m]) == 2)
    rng = np.random.default_rng(SEED)
    lock_m = sorted(rng.choice(fc, 6, replace=False).tolist()) + sorted(rng.choice(vbn2, 16, replace=False).tolist())
    locked = sorted(s for m in lock_m for s in by[m])
    pretrain = sorted([s for s in s17["pretrain"] if mouse[s] not in set(lock_m)] + s17["locked"])
    dev = sorted(s17["dev"])
    sets = {"pretrain": pretrain, "dev": dev, "locked": locked, "mouse": mouse,
            "n_mice": {g: len({mouse[s] for s in v}) for g, v in (("pretrain", pretrain), ("dev", dev), ("locked", locked))},
            "n_sessions": {"pretrain": len(pretrain), "dev": len(dev), "locked": len(locked)}}
    mice = {g: {mouse[s] for s in sets[g]} for g in ("pretrain", "dev", "locked")}
    assert not (mice["pretrain"] & mice["dev"]) and not (mice["pretrain"] & mice["locked"]) and not (mice["dev"] & mice["locked"])
    # scaling subsets: nested, seeded, by mouse
    pm = sorted(mice["pretrain"]); order = rng.permutation(len(pm)).tolist()
    sets["scale"] = {"50": sorted(pm[i] for i in order[: len(pm) // 2]), "25": sorted(pm[i] for i in order[: len(pm) // 4])}
    OUT.mkdir(parents=True, exist_ok=True)
    SETS.write_text(json.dumps(sets, indent=1) + "\n")
    print(sets["n_mice"], sets["n_sessions"])


if __name__ == "__main__":
    main()
