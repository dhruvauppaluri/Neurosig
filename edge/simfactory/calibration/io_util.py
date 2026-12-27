"""Download and path helpers. Large files stay under data/, which is gitignored."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "data" / "neuropixels" / "bf2_calibration"
S3_BASE = "https://ibl-brain-wide-map-public.s3.amazonaws.com/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
USER_AGENT = "neurosig-brain-factory-2"
_S3_LIST_CACHE: dict[tuple[str, str, int], list[tuple[str, int]]] = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def download_url(url: str, dest: Path, *, retries: int = 4, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}: {last_error}")


def s3_url(key: str) -> str:
    return S3_BASE + urllib.parse.quote(key, safe="/")


def s3_list(prefix: str, *, delimiter: str = "", max_keys: int = 1000) -> list[tuple[str, int]]:
    cache_key = (prefix, delimiter, max_keys)
    cached = _S3_LIST_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    keys: list[tuple[str, int]] = []
    token = None
    while True:
        query = {
            "list-type": "2",
            "prefix": prefix,
            "max-keys": str(max_keys),
        }
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        url = S3_BASE + "?" + urllib.parse.urlencode(query)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            root = ET.fromstring(response.read())
        for contents in root.findall("s3:Contents", S3_NS):
            key = contents.find("s3:Key", S3_NS).text or ""
            size = int(contents.find("s3:Size", S3_NS).text or 0)
            keys.append((key, size))
        truncated = (root.find("s3:IsTruncated", S3_NS).text or "false").lower() == "true"
        next_token = root.find("s3:NextContinuationToken", S3_NS)
        if not truncated or next_token is None or not next_token.text:
            break
        token = next_token.text
    _S3_LIST_CACHE[cache_key] = list(keys)
    return keys


def alf_filename_matches(name: str, filename: str) -> bool:
    """Return True for exact ALF names or UUID-suffixed public copies.

    ``spikes.times.npy`` must match ``spikes.times.<uuid>.npy``. Splitting on
    the first dot is wrong because ALF object names already contain a dot.
    """
    if name == filename:
        return True
    if "." not in filename:
        return False
    stem, ext = filename.rsplit(".", 1)
    suffix = "." + ext
    if not name.endswith(suffix):
        return False
    name_stem = name[: -len(suffix)]
    return name_stem == stem or name_stem.startswith(stem + ".")


def find_s3_object(directory_prefix: str, filename: str) -> tuple[str, int] | None:
    """Match ALF files whose public names include a dataset UUID."""
    if not directory_prefix.endswith("/"):
        directory_prefix += "/"
    same_dir: list[tuple[str, int]] = []
    nested: list[tuple[str, int]] = []
    for key, size in s3_list(directory_prefix):
        name = key.rsplit("/", 1)[-1]
        if not alf_filename_matches(name, filename):
            continue
        relative = key[len(directory_prefix) :] if key.startswith(directory_prefix) else name
        if "/" not in relative:
            same_dir.append((key, size))
        else:
            nested.append((key, size))
    matches = same_dir or nested
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[0]


def alyx_token() -> str:
    payload = json.dumps({"username": "intbrainlab", "password": "international"}).encode()
    request = urllib.request.Request(
        "https://openalyx.internationalbrainlab.org/auth-token",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        return str(json.loads(response.read().decode())["token"])


def alyx_get(path: str, token: str, *, retries: int = 8) -> Any:
    request = urllib.request.Request(
        "https://openalyx.internationalbrainlab.org/" + path.lstrip("/"),
        headers={
            "Authorization": f"Token {token}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504}:
                raise
            time.sleep(min(30.0, 1.5 * (2 ** attempt)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(min(30.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"Alyx request failed for {path}: {last_error}")
