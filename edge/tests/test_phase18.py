"""Phase 18 tests: split disjointness and provenance, held-out Gabor lattice, store filtering, EMA/smoothing step runs."""
import json, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SETS = ROOT / "reports/phase18/sets18.json"


def test_heldout_lattice():
    from scripts.phase18.split18 import heldout_positions, GRID
    h = heldout_positions()
    assert len(h) == 27 and len(set(h)) == 27
    pos = {tuple(float(a) for a in p.split("_")) for p in h}
    # every held-out position has a trained (not held-out) 4-neighbour wherever the grid allows
    for x, y in pos:
        nb = [(x + dx, y + dy) for dx, dy in ((10, 0), (-10, 0), (0, 10), (0, -10)) if x + dx in GRID and y + dy in GRID]
        assert any(n not in pos for n in nb)


@pytest.mark.skipif(not SETS.exists(), reason="sets18.json not written")
def test_sets_disjoint_and_locked_from_p17_pretrain():
    s = json.loads(SETS.read_text()); s17 = json.loads((ROOT / "reports/phase17/sets17.json").read_text())
    m = {g: {s["mouse"][x] for x in s[g]} for g in ("pretrain", "dev", "locked")}
    assert not m["pretrain"] & m["dev"] and not m["pretrain"] & m["locked"] and not m["dev"] & m["locked"]
    assert set(s["locked"]) <= set(s17["pretrain"])            # never evaluated in Phase 17
    assert set(s17["locked"]) <= set(s["pretrain"])            # used Phase 17 locked mice only train
    assert set(s["scale"]["25"]) <= set(s["scale"]["50"]) <= m["pretrain"]
    assert s["n_mice"]["locked"] == 22


def test_store_drops_heldout_gabor(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sys.argv = ["x"]
    from scripts.phase18 import train18 as T
    d = tmp_path / "s1"; d.mkdir()
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(81), 3).astype(np.int16)
    np.save(d / "vbn_gabor_X.npy", rng.poisson(0.5, (len(y), 12, 25)).astype(np.uint8)); np.save(d / "vbn_gabor_y.npy", y)
    np.savez(d / "units.npz", groups=np.zeros(12, int), feats=np.zeros((12, 14), np.float32), mu=np.ones(12, np.float32), sd=np.ones(12, np.float32))
    (d / "meta.json").write_text(json.dumps({"tasks": {"vbn_gabor": len(y)}}))
    monkeypatch.setattr(T, "CACHE", tmp_path)
    held = np.arange(0, 81, 3)
    st = T.Store(["s1"], held).s["s1"]
    X, yy, tr, mo = st["tasks"]["vbn_gabor"]
    used = np.concatenate([tr, mo])
    assert not np.isin(yy[used], held).any() and len(used) == len(y) - 3 * len(held)
    rng2 = np.random.default_rng(1)
    for _ in range(20):
        _, yb = T.batch_trials(st, "vbn_gabor", 64, rng2, "cpu")
        assert not np.isin(yb.numpy(), held).any()


def test_scratch_controls():
    pytest.importorskip("sklearn"); pytest.importorskip("torch")
    from scripts.phase18 import eval18 as E
    from edge.phase16 import shared as S
    rng = np.random.default_rng(0); U = 30
    L = rng.normal(size=(U, U)); mean = rng.normal(size=(20, U)) * 2
    draw = lambda y: mean[y] + rng.normal(size=(len(y), U)) @ L.T * 0.3
    ys = np.repeat(np.arange(12) * 3, 40); fit = E.scratch_fit(draw(ys // 3), ys)        # non-contiguous seen labels
    y = np.repeat(np.arange(8), 2); yt = np.repeat(np.arange(8), 30)
    for how in ("seen_lda", "seen_cov"):
        P = E.scratch_probs(fit, how, draw(y + 12), y, draw(yt + 12), 8)
        assert P.shape == (240, 8) and np.allclose(P.sum(1), 1, atol=1e-5)
        assert S.bacc(yt, P.argmax(1)) > 0.5                                             # chance 0.125
    assert set(E.CONTROLS) <= set(E.methods_for("gabor_new27", ["main_s0"]))
    assert not set(E.CONTROLS) & set(E.methods_for("gabor_seen54", ["main_s0"]))
