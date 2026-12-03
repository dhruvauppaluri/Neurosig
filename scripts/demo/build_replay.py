"""Build demo/replay.html (one self-contained file, works offline) from demo/replay.template.html, demo/replay_data.json and the
locked Phase 17 summary. Every number on the page comes from those two JSON files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = json.loads((ROOT / "demo/replay_data.json").read_text())
assert D["set"] == "dev"
F = json.loads((ROOT / "reports/phase17/eval17_summary.json").read_text())["sets"]["locked"]["families"]["vbn_gabor"]
ks = [str(k) for k in D["ks"]]
L = {"ks": D["ks"], "n_mice": F["n_mice"], "ceiling": F["ceiling_mean"],
     "main": [F["mean_curve"]["main:readin"][k] for k in ks], "pmlr": [F["mean_curve"]["pmlr"][k] for k in ks],
     "n_pos": [F["paired"]["main:readin - pmlr"][k]["n_positive"] for k in ks]}
P13 = ROOT / "reports/phase13"
W = {"images": [], "side": []}                                    # Phase 13 within-session logistic regression on unit counts
for sp in ("dev", "select", "final"):
    a = json.loads((P13 / f"allen13_within_{sp}.json").read_text())["sessions"]
    W["images"] += [{"split": sp, "acc": v["tasks"]["NS_image118"]["lr:counts"]["balanced_accuracy"]} for v in a.values()]
    q = json.loads((P13 / f"ibl13_{sp}.json").read_text())["summary"]
    b, c = q["T2_side"]["balanced_accuracy_mean"], q["T5_choice"]["balanced_accuracy_mean"]
    per = q["T2_side"]["per_session_balanced_accuracy"]["lr:counts"]
    W["side"].append({"split": sp, "mean": b["lr:counts"], "still": b["ctrl:still_trials_counts"], "shuf": b["ctrl:shuffled_labels"],
                      "choice": c["lr:counts"], "sessions": list(per.values()) if isinstance(per, dict) else per})
h = (ROOT / "demo/replay.template.html").read_text()
assert h.count("/*DATA*/null") == 1 and h.count("/*LOCKED*/null") == 1 and h.count("/*P13*/null") == 1
h = h.replace("/*DATA*/null", json.dumps(D, separators=(",", ":"))).replace("/*LOCKED*/null", json.dumps(L)).replace("/*P13*/null", json.dumps(W))
head = '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n'
(ROOT / "demo/replay.html").write_text(head + h)
print("demo/replay.html", round(len(h) / 1024), "KB", L, W)
