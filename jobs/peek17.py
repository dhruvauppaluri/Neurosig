import sys, h5py, remfile, numpy as np
url = sys.argv[1]
f = h5py.File(remfile.File(url), "r")
print("top", list(f.keys()))
iv = f.get("intervals", {})
for k in iv:
    g = iv[k]; n = len(g["start_time"])
    cols = [c for c in g.keys() if c not in ("start_time", "stop_time", "id", "tags", "tags_index", "timeseries", "timeseries_index")]
    print(f"  {k}: n={n}", cols[:14])
u = f["units"]; print("units cols", list(u.keys())[:40]); print("n units", len(u["id"]))
