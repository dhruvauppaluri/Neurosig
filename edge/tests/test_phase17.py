"""Phase 17 tests (data/dl-venv): augmentation, frozen new-mouse fitting, meta step isolation, split disjointness."""
import copy, json, sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from edge.phase17 import model17 as M  # noqa: E402


def _model():
    torch.manual_seed(0)
    m = M.Model17({"a": 4, "b": 3}, 14, d=16, width=32, layers=2, heads=2, ff=64)
    rng = np.random.default_rng(0)
    for s, U in (("s1", 30), ("s2", 40)):
        m.add_session(s, rng.integers(0, 37, U), rng.normal(size=(U, 14)).astype(np.float32))
    return m


def test_augment_shapes_and_nonnegative():
    x = torch.poisson(torch.full((8, 20, 25), 0.5))
    y = M.augment(x)
    assert y.shape == x.shape and float(y.min()) >= 0
    z = M.unit_dropout(torch.randn(8, 20, 25), p=0.5)
    zero_units = (z.abs().sum(2) == 0).float().mean()
    assert 0.2 < float(zero_units) < 0.8


def test_fit_new_only_changes_new_session():
    m = _model()
    rng = np.random.default_rng(1)
    m.add_session("new", rng.integers(0, 37, 25), rng.normal(size=(25, 14)).astype(np.float32))
    before = copy.deepcopy({k: v.clone() for k, v in m.state_dict().items()})
    X = torch.randn(40, 25, 25); y = torch.randint(0, 4, (40,))
    M.fit_new(m, "new", X, y, "a", lam=1.0, iters=10)
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and changed <= {"D.new", "b.new"}, changed
    assert all(p.requires_grad for p in m.shared_params())
    P = M.predict(m, "new", X, m.heads["a"])
    assert P.shape == (40, 4) and np.allclose(P.sum(1), 1, atol=1e-5)


def test_fit_new_fresh_head_leaves_pretrained_head():
    m = _model()
    m.add_session("new", np.zeros(10, int), np.zeros((10, 14), np.float32))
    w = m.heads["a"].weight.clone()
    head = M.fit_new(m, "new", torch.randn(30, 10, 25), torch.randint(0, 5, (30,)), "a", fresh_head=True, n_classes=5, iters=5)
    assert head.out_features == 5 and torch.equal(w, m.heads["a"].weight)


def test_meta_step_does_not_train_session_readin():
    sys.argv = ["x"]
    from scripts.phase17 import train17 as T
    m = _model()
    rng = np.random.default_rng(0)
    X = rng.poisson(0.5, (60, 30, 25)).astype(np.uint8); y = np.tile(np.arange(4), 15)
    st = {"tasks": {"a": (X, y, 54)}, "mu": X.mean((0, 2)).astype(np.float32), "sd": X.std((0, 2)).astype(np.float32) + 1e-3,
          "groups": np.zeros(30, int)}
    T.CFG.update(d=16, micro=16)
    loss, name = T.loss_meta(m, "s1", st, rng, "cpu")
    loss.backward()
    assert name == "meta" and m.D["s1"].grad is None and m.heads["a"].weight.grad is not None


def test_sets_are_disjoint_by_mouse():
    p = ROOT / "reports/phase17/sets17.json"
    if not p.exists():
        pytest.skip("sets17.json not written yet")
    s = json.loads(p.read_text())
    mice = {g: {s["mouse"][x] for x in s[g]} for g in ("pretrain", "dev", "locked")}
    assert not mice["pretrain"] & mice["dev"] and not mice["pretrain"] & mice["locked"] and not mice["dev"] & mice["locked"]
