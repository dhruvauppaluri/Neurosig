#!/usr/bin/env bash
# Phase 18 on the RTX 5070 Ti (WSL2 Ubuntu). Run from the repo root inside WSL. Idempotent.
#   1) venv with CUDA 12.8 PyTorch (Blackwell / sm_120 needs cu128 builds)
#   2) build the training cache (data/phase17/cache) from data/phase14 + data/phase17 raw inputs
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ ! -x .venv18/bin/python ]; then
  python3 -m venv .venv18
  .venv18/bin/pip install -q --upgrade pip
  .venv18/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu128
  .venv18/bin/pip install -q numpy scipy scikit-learn pandas h5py
fi
.venv18/bin/python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else "-",
      "bf16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
x = torch.randn(4096, 4096, device="cuda"); print("matmul ok", float((x @ x).mean()))
EOF
# cache: one process per session, 8 at a time (prep17 skips sessions already built)
.venv18/bin/python -c "
import json; s=json.load(open('reports/phase17/sets17.json')); print('\n'.join(x for g in ('pretrain','dev','locked') for x in s[g]))" \
  | xargs -P 8 -I{} .venv18/bin/python -W ignore edge/phase17/prep17.py {} >/dev/null
ls data/phase17/cache | wc -l
