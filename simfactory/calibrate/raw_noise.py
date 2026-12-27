"""Measured AP-band noise from one raw 1 s chunk per fetched insertion.

The public ``.ap.cbin`` files are compressed in independent 1 s chunks (mtscomp: zlib over int16 time differences),
so one chunk can be read with a single HTTP range request (about 9 MB) instead of the 20-40 GB file. Only the
insertions already selected for the calibration and validation splits are read; a locked insertion raises.

    data/calib-venv/bin/python -m simfactory.calibrate.raw_noise
writes reports/simfactory/raw_noise.json (statistics, urls, bytes, sha256) and caches chunks under data/simfactory.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from typing import Any
import urllib.request
import xml.etree.ElementTree as ElementTree
import zlib

import numpy as np

from simfactory.calibrate import splits
from simfactory.calibrate.fetch import DATA_DIR, LockedInsertionError, RAW_DIR
from simfactory.stats import trace_statistics

BUCKET = "https://ibl-brain-wide-map-public.s3.amazonaws.com/"
CHUNK_T_S = 750.0                 # middle of the 600-900 s spike window
AP_LSB_UV = 2.34375               # Neuropixels 1.0, AP gain 500, 10 bit over +-0.6 V; checked against the meta file
N_AP = 384
OUT_PATH = splits.REPO / "reports" / "simfactory" / "raw_noise.json"
CHUNK_DIR = DATA_DIR / "raw" / "ap_chunks"
WORKERS = 3


def _get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    request = urllib.request.Request(url)
    if byte_range is not None:
        request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1] - 1}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2.0 ** attempt)
    raise AssertionError("unreachable")


def list_keys(prefix: str) -> dict[str, int]:
    root = ElementTree.fromstring(_get(f"{BUCKET}?list-type=2&prefix={prefix}&max-keys=200"))
    ns = root.tag[: root.tag.index("}") + 1]
    return {item.find(f"{ns}Key").text: int(item.find(f"{ns}Size").text) for item in root.iter(f"{ns}Contents")}


def decode_chunk(raw: bytes, header: dict[str, Any]) -> np.ndarray:
    """One mtscomp chunk to int16 [samples, channels]."""
    if header.get("do_spatial_diff"):
        raise ValueError("spatially differenced chunks are not supported")
    flat = np.frombuffer(zlib.decompress(raw), dtype=header["dtype"])
    chunk = flat.reshape((-1, int(header["n_channels"])), order=header.get("chunk_order", "F"))
    return np.cumsum(chunk, axis=0, dtype=np.int16) if header["do_time_diff"] else chunk


def ap_gain(meta: str) -> float:
    """AP gain of channel 0 from the imro table of a Neuropixels 1.0 meta file."""
    line = next(row for row in meta.splitlines() if row.startswith("~imroTbl="))
    return float(line.split(")(")[1].split(" ")[3])


def measure(trace_uv: np.ndarray, fs: float, xyz_um: np.ndarray) -> dict[str, Any]:
    """Noise summary before and after common-median referencing. The same function is used on simulated traces."""
    out: dict[str, Any] = {}
    for name, x in (("raw", trace_uv), ("car", trace_uv - np.median(trace_uv, axis=1, keepdims=True))):
        stats = trace_statistics(x, fs, xyz_um)
        live = ~stats["dead_mask"]
        noise = stats["noise_mad_uv"][live]
        out[name] = {"noise_median_uv": float(np.median(noise)), "noise_p10_uv": float(np.percentile(noise, 10)),
                     "noise_p90_uv": float(np.percentile(noise, 90)),
                     "ln_noise_channel_sd": float(np.std(np.log(noise))),
                     "dead_fraction": stats["dead_fraction"],
                     "psd_band_edges_hz": np.round(stats["psd_band_edges_hz"], 2).tolist(),
                     "psd_band_uv2_per_hz": stats["psd_band_uv2_per_hz"].tolist(),
                     "channel_correlation_by_distance": stats["channel_correlation_by_distance"]}
    return out


def fetch_one(row: dict[str, Any], session_path: str,
              allowed: tuple[str, ...] = (splits.CALIBRATION, splits.VALIDATION)) -> dict[str, Any]:
    """Read and measure one chunk. Only final_check.py passes ``allowed``."""
    if row["split"] not in allowed:
        raise LockedInsertionError(f"{row['pid']} is in the {row['split']} split; it is never fetched")
    keys = list_keys(f"data/{session_path}/raw_ephys_data/{row['probe']}/")
    find = lambda part, end: next(k for k in keys if part in k and k.endswith(end))  # noqa: E731
    ch_key, bin_key, meta_key = find(".ap.", ".ch"), find(".ap.", ".cbin"), find(".ap.", ".meta")
    header = json.loads(_get(BUCKET + ch_key))
    gain = ap_gain(_get(BUCKET + meta_key).decode())
    if gain != 500.0:
        raise ValueError(f"{row['pid']}: AP gain {gain}, the LSB constant assumes 500")
    index = min(int(CHUNK_T_S), len(header["chunk_offsets"]) - 2)
    span = (int(header["chunk_offsets"][index]), int(header["chunk_offsets"][index + 1]))
    cache = CHUNK_DIR / f"{row['pid']}.chunk{index}.bin"
    raw = cache.read_bytes() if cache.exists() else _get(BUCKET + bin_key, span)
    if len(raw) != span[1] - span[0]:
        raise OSError(f"{row['pid']}: short chunk")
    if not cache.exists():
        cache.write_bytes(raw)
    trace = decode_chunk(raw, header)[:, :N_AP].astype(np.float64) * AP_LSB_UV
    xy = np.load(RAW_DIR / row["pid"] / f"alf__{row['probe']}__pykilosort__channels.localCoordinates.npy")
    xyz = np.column_stack([xy[:, 0], xy[:, 1], np.zeros(len(xy))])
    trace = trace[:, : len(xyz)]
    return {"pid": row["pid"], "split": row["split"], "chunk_index": index, "n_channels": int(trace.shape[1]),
            "source": {"url": BUCKET + bin_key, "byte_range": list(span), "bytes": len(raw),
                       "sha256": hashlib.sha256(raw).hexdigest()},
            "stats": measure(trace, float(header["sample_rate"]), xyz)}


def main() -> None:
    manifest = json.loads(splits.MANIFEST_PATH.read_text())
    chosen = [*manifest["fetch_selection"]["calibration"], *manifest["fetch_selection"]["validation"]]
    rows = {r["pid"]: r for r in manifest["insertions"] if r["pid"] in set(chosen)}
    datasets = splits.dataset_table()
    paths = datasets.drop_duplicates("eid").set_index("eid")["session_path"]
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda pid: fetch_one(rows[pid], str(paths[rows[pid]["eid"]])), chosen))
    OUT_PATH.write_text(json.dumps({
        "version": "raw-noise-1", "command": "python -m simfactory.calibrate.raw_noise",
        "method": "one raw 1 s AP chunk per insertion; 300 Hz zero-phase high-pass; MAD / 0.6745 per live channel",
        "lsb_uv": AP_LSB_UV, "total_bytes": sum(r["source"]["bytes"] for r in results), "insertions": results,
    }, indent=1) + "\n")
    for r in results:
        s = r["stats"]
        print(r["split"][:5], r["pid"][:8], "raw", round(s["raw"]["noise_median_uv"], 2),
              "car", round(s["car"]["noise_median_uv"], 2), "ch sd", round(s["car"]["ln_noise_channel_sd"], 3),
              "corr raw", [round(c["median_corr"], 2) for c in s["raw"]["channel_correlation_by_distance"]],
              "car", [round(c["median_corr"], 2) for c in s["car"]["channel_correlation_by_distance"]])


if __name__ == "__main__":
    main()
