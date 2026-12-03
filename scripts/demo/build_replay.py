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
h = (ROOT / "demo/replay.template.html").read_text()
assert h.count("/*DATA*/null") == 1 and h.count("/*LOCKED*/null") == 1
h = h.replace("/*DATA*/null", json.dumps(D, separators=(",", ":"))).replace("/*LOCKED*/null", json.dumps(L))
head = '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n'
(ROOT / "demo/replay.html").write_text(head + h)
print("demo/replay.html", round(len(h) / 1024), "KB", L)
