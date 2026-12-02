#!/usr/bin/env bash
# Unpack neurosig18_inputs.zip from the Windows Downloads folder into the repo (idempotent; Python zipfile, no unzip needed).
cd "$(dirname "$0")/../.."
Z=/mnt/c/Users/dhruv/Downloads/neurosig18_inputs.zip
[ -f "$Z" ] || { echo "no zip at $Z"; exit 1; }
python3 - "$Z" <<'PY'
import sys, zipfile, glob
z = zipfile.ZipFile(sys.argv[1])
bad = z.testzip()
if bad: sys.exit(f"corrupt member {bad}")
z.extractall(".")
print("unzipped:", len(glob.glob("data/phase14/*.npz")), "BO,", len(glob.glob("data/phase17/s_*.npz")), "FC/VBN")
PY
