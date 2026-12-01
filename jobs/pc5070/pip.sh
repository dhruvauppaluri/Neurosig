#!/usr/bin/env bash
set -e; cd "$(dirname "$0")/../.."
[ -x .venv18/bin/python ] || python3 -m venv .venv18
.venv18/bin/pip install -q --upgrade pip
.venv18/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu128
.venv18/bin/pip install -q numpy scipy scikit-learn pandas h5py
.venv18/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"
echo PIP_DONE
