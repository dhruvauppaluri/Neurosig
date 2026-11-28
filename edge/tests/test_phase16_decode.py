"""Phase 16 Part B decoding tests (data/dl-venv: torch, scikit-learn).

  fold leakage      repeat-grouped folds, inner split, calibration split, k sampling and mouse-level folds never
                    share a trial / mouse between fit and evaluation
  frozen backbone   read-in-only fitting leaves every backbone parameter bit-identical and changes only the read-in
  above chance      within-session models and the shared cross-mouse model decode synthetic data above chance
  checkpoints       an interrupted, resumed pretraining equals an uninterrupted one
"""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge.phase16 import shared as S  # noqa: E402


def _y(n_per=12, n_cls=4, seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.repeat(np.arange(n_cls), 3)) for _ in range(n_per // 3)])


# ------------------------------------------------------------------------------------------------- fold leakage
def test_repeat_folds_partition_and_group_repeats():
    y = _y(20, 5)
    f = S.repeat_folds(y, 5)
    r = S.repeat_index(y)
    assert set(f) == set(range(5))
    for c in np.unique(y):                       # every class in every fold, whole contiguous repeat blocks
        fc, rc = f[y == c], r[y == c]
        assert set(fc) == set(range(5))
        for k in range(5):
            rr = np.sort(rc[fc == k])
            assert np.all(np.diff(rr) == 1)
        assert np.all(np.diff(fc) >= 0)          # time order: later repeats never in an earlier fold
    for k in range(5):                           # train/test disjoint by construction and exhaustive
        assert np.sum(f == k) + np.sum(f != k) == len(y)


def test_inner_and_calibration_splits_are_disjoint_and_time_ordered():
    y = _y(20, 4)
    tr = S.repeat_folds(y, 5) != 0
    inner = S.inner_split(y[tr])
    assert inner.any() and (~inner).any()
    yt = y[tr]
    for c in np.unique(yt):                      # validation = latest repeats of each class
        ix = np.flatnonzero(yt == c)
        assert np.all(ix[inner[ix]].min() > ix[~inner[ix]].max())
    pool, test = S.calib_split(y)
    assert not np.any(pool & test) and np.all(pool | test)
    for k in (0, 1, 5, 100):
        s = S.sample_k(y, pool, k, seed=3)
        assert np.all(pool[s]) and len(np.unique(s)) == len(s)
        for c in np.unique(y):
            assert np.sum(y[s] == c) == min(k, np.sum(pool & (y == c)))
    assert np.array_equal(S.sample_k(y, pool, 5, 1), S.sample_k(y, pool, 5, 1))


def test_mouse_folds_hold_each_mouse_out_once():
    mice = [str(i) for i in range(24)]
    for folds in (S.lomo(mice), S.group_folds([mice[i::4] for i in range(4)])):
        held = [t for _, te in folds for t in te]
        assert sorted(held) == sorted(mice)
        for tr, te in folds:
            assert not set(tr) & set(te) and set(tr) | set(te) == set(mice)


# ---------------------------------------------------------------------------------------------- frozen backbone
def _mice(n_mice=4, n_per=30, n_cls=4, seed=0, T=10):
    """Synthetic mice whose units share tuning through their label-free group (so cross-mouse transfer exists)."""
    rng = np.random.default_rng(seed)
    gt = rng.normal(0, 1.2, (n_cls, S.N_GROUPS))
    out = {}
    for m in range(n_mice):
        U = int(rng.integers(40, 70))
        area, layer, typ = rng.integers(0, 6, U), rng.integers(0, 3, U), rng.integers(0, 2, U)
        g = S.unit_groups(area, layer, typ)
        y = np.tile(np.arange(n_cls), n_per)
        lam = 0.5 * np.exp(0.6 * (gt[:, g] + rng.normal(0, 0.3, (n_cls, U))))[y][:, :, None] * np.ones(T)
        X = rng.poisson(lam).astype(np.uint8)
        mu, sd = S.unit_stats(X)
        out[f"m{m}"] = (X, y, g, mu, sd)
    return out


def test_readin_only_fit_freezes_backbone():
    data = _mice()
    train = {k: v for k, v in data.items() if k != "m3"}
    model = S.pretrain_shared(train, 4, "gru", hidden=32, layers=1, epochs=2, batch=32)
    before = copy.deepcopy(model.backbone.state_dict())
    other = copy.deepcopy(model.readins["m0"].state_dict())
    X, y, g, mu, sd = data["m3"]
    Z = S.zscore(X, mu, sd)
    model = S.fit_readin(model, Z[:20], y[:20], g, lam=1.0, iters=20, mouse="m3")
    for k, v in model.backbone.state_dict().items():
        assert torch.equal(v, before[k]), k
    for k, v in model.readins["m0"].state_dict().items():
        assert torch.equal(v, other[k]), k
    assert model.readins["m3"].D.abs().sum() > 0
    assert all(p.requires_grad for p in model.backbone.parameters())  # restored for later pretraining
    m0 = S.fit_readin(model, None, None, g, mouse="z")                 # k = 0: group prior only
    assert float(m0.readins["z"].D.abs().sum()) == 0.0


# ------------------------------------------------------------------------------------------------- above chance
def test_within_session_models_above_chance():
    X, y, _ = S.synthetic_session(n_per_class=40, n_classes=4, n_units=50, T=10, seed=1)
    f = S.repeat_folds(y, 5)
    tr, te = f != 4, f == 4
    A, B = S.standardize(X[tr].sum(2), X[te].sum(2))
    _, _, P = S.softmax_lr(A, y[tr], 4, 1e-2, Xte=B)
    assert S.bacc(y[te], P.argmax(1)) > 0.6
    mu, sd = S.unit_stats(X[tr])
    net = S.make_net("gru", 50, 10, 4)
    net, _, _ = S.train_net(net, S.zscore(X[tr], mu, sd), y[tr], fixed_epochs=15, seed=0)
    assert S.bacc(y[te], S.predict_net(net, S.zscore(X[te], mu, sd)).argmax(1)) > 0.5


def test_shared_model_transfers_above_chance():
    data = _mice(n_mice=5, n_per=40, seed=2)
    train = {k: v for k, v in data.items() if k != "m4"}
    model = S.pretrain_shared(train, 4, "gru", hidden=48, layers=1, epochs=8, batch=32, lr=3e-3)
    X, y, g, mu, sd = data["m4"]
    Z = S.zscore(X, mu, sd)
    pool, test = S.calib_split(y)
    m0 = S.fit_readin(copy.deepcopy(model), None, None, g, mouse="m4")
    acc0 = S.bacc(y[test], S.predict_shared(m0, Z[test], "m4").argmax(1))
    s = S.sample_k(y, pool, 5, 0)
    m5 = S.fit_readin(copy.deepcopy(model), Z[s], y[s], g, lam=1.0, iters=30, mouse="m4")
    acc5 = S.bacc(y[test], S.predict_shared(m5, Z[test], "m4").argmax(1))
    assert acc0 > 0.4 and acc5 > 0.4                       # chance 0.25


# -------------------------------------------------------------------------------------------------- checkpoints
def test_pretrain_checkpoint_resume_matches(tmp_path):
    torch.set_num_threads(1)
    data = _mice(n_mice=2, n_per=10)
    full = S.pretrain_shared(data, 4, "gru", hidden=16, layers=1, epochs=3, batch=16)
    ck = str(tmp_path / "p.pt")
    S.pretrain_shared(data, 4, "gru", hidden=16, layers=1, epochs=3, batch=16, ckpt=ck, stop_after=2)
    res = S.pretrain_shared(data, 4, "gru", hidden=16, layers=1, epochs=3, batch=16, ckpt=ck)
    for k, v in full.state_dict().items():
        assert torch.allclose(v, res.state_dict()[k], atol=1e-6), k
    assert os.path.exists(ck)
