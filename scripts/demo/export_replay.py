"""Export data for the decoder replay page (demo/replay.html): one DEV session, Phase 17 `main` read-in vs from-scratch pmlr.

Nothing is selected on results: the session is drawn with SEED from the Phase 17 dev VBN sessions, and the shown trials are
drawn with SEED from that session's test half. Regularisation = reports/phase17/frozen17.json. Calibration seed 0.
Dev data only: refuses any session that is not in the dev set of both phases. Output: demo/replay_data.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from edge.phase16 import shared as S  # noqa: E402
from edge.phase17 import model17 as M  # noqa: E402
from scripts.phase17 import eval17 as E  # noqa: E402

SEED, N_SHOW, KS, T = 20261204, 40, (1, 2, 5, 10, 20), "vbn_gabor"


def main():
    s17 = json.loads((ROOT / "reports/phase17/sets17.json").read_text()); s18 = json.loads((ROOT / "reports/phase18/sets18.json").read_text())
    cand = sorted(x for x in s17["dev"] if s17["mouse"][x].startswith("vbn"))
    rng = np.random.default_rng(SEED); s = str(rng.choice(cand))
    assert s in s17["dev"] and s in s18["dev"]
    fz = json.loads(E.FROZEN.read_text())["choice"]; vocab = json.loads((ROOT / "data/phase17/vocab17.json").read_text())[T]
    meta, u, data = E.load(s); X, yraw = data[T]; y, cls = E.remap(yraw); Z = E.zs(X, u); pool, test = S.calib_split(y)
    te = np.flatnonzero(test); show = np.sort(rng.choice(te, N_SHOW, replace=False)); at = np.searchsorted(te, show)
    dev = os.environ.get("NS17_DEVICE", "cpu"); m = E.load_run("main", dev)[0]; m.add_session(s, u["groups"], u["feats"])
    saved = json.loads((ROOT / f"reports/phase17/eval/{s}.json").read_text())["tasks"][T]
    out = {"session": s, "mouse": s17["mouse"][s], "set": "dev", "task": T, "seed": SEED, "n_units": int(X.shape[1]), "n_test": int(len(te)),
           "classes": [vocab[c] for c in cls], "ks": list(KS), "ceiling": saved["ceiling"]["ceiling"], "acc": {"pmlr": {}, "main": {}},
           "acc_saved_seed0": {"pmlr": {}, "main": {}}, "trials": []}
    P = {"pmlr": {}, "main": {}}
    for k in KS:
        ix = S.sample_k(y, pool, k, 0)
        lp, lm = fz["pmlr"][T][str(k)], fz["main:readin"][T][str(k)]
        P["pmlr"][k] = np.asarray(S.softmax_lr(Z[ix].sum(2), y[ix], len(cls), float(lp), Xte=Z[test].sum(2))[2])
        with torch.no_grad():
            m.D[s].zero_(); m.b[s].zero_()
        M.fit_new(m, s, torch.as_tensor(Z[ix], device=dev), torch.as_tensor(cls[y[ix]], device=dev), T, lam=float(lm), iters=30)
        q = M.predict(m, s, torch.as_tensor(Z[test], device=dev), m.heads[T])[:, cls]; P["main"][k] = q / q.sum(1, keepdims=True)
        for n, key, lam in (("pmlr", "pmlr", lp), ("main", "main:readin", lm)):
            out["acc"][n][k] = float(S.bacc(y[test], P[n][k].argmax(1)))
            out["acc_saved_seed0"][n][k] = next(v[0] for a, v in saved[key][str(k)].items() if float(a) == float(lam))
        print(k, {n: (round(out["acc"][n][k], 4), round(out["acc_saved_seed0"][n][k], 4)) for n in P}, flush=True)
    for i, a in zip(show, at):
        uu, tt = np.nonzero(X[i])
        out["trials"].append({"y": int(y[i]), "spk": [[int(a_), int(b_), int(X[i][a_, b_])] for a_, b_ in zip(uu, tt)],
                              "p": {n: {k: [round(float(v), 4) for v in P[n][k][a]] for k in KS} for n in P}})
    (ROOT / "demo").mkdir(exist_ok=True); (ROOT / "demo/replay_data.json").write_text(json.dumps(out, separators=(",", ":")))
    print("session", s, "units", X.shape[1], "classes", len(cls), "test", len(te))


if __name__ == "__main__":
    main()
