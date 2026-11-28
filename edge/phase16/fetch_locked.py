"""Phase 16 Part B: fetch the 2 never-opened Allen locked mice through the existing Phase 14 path (data/allen-venv).

742951821 and 761418226 are the 7th and 8th Phase 15 final candidates (reports/phase15/allen_split15.json); Phase 15
stopped after the first 6 eligible, so no phase has opened them. They are cached with the unchanged Phase 14 format
(scripts/phase14/fetch_allen14.process -> data/phase14/allen_<sess>.npz). The inventory records only the fetch status
and shape metadata returned by process(); no decoding happens here.
Usage: data/allen-venv/bin/python -m edge.phase16.fetch_locked
"""
import json, socket, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LOCKED = ("742951821", "761418226")
INV = ROOT / "reports/phase16/decode/locked_inventory16.json"


def main():
    socket.setdefaulttimeout(300)
    import scripts.phase14.fetch_allen14 as F
    by = {F.sess_of(a): a for a in F.ASSETS}
    inv = json.loads(INV.read_text()) if INV.exists() else {}
    for s in LOCKED:
        if inv.get(s, {}).get("status") == "ok" and (ROOT / f"data/phase14/allen_{s}.npz").exists():
            continue
        t = time.time()
        for attempt in range(3):
            try:
                r = F.process(by[s]); break
            except (TimeoutError, OSError) as e:
                r = {"status": f"failed: {type(e).__name__}: {str(e)[:100]}"}
                print(s, "network error, retry", attempt + 1, flush=True)
            except Exception as e:  # noqa: BLE001
                r = {"status": f"failed: {type(e).__name__}: {str(e)[:100]}"}; break
        r["group"] = "phase16_locked"; r["fetch_seconds"] = round(time.time() - t)
        inv[s] = r
        print(s, r["status"], r.get("n_vis_good_units"), f"{time.time() - t:.0f}s", flush=True)
        INV.parent.mkdir(parents=True, exist_ok=True)
        INV.write_text(json.dumps(inv, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
