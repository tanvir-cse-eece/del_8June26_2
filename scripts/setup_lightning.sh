#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip
python -m pip install -r requirements-data.txt
python -m pip install -r requirements-lightning.txt
python -m pip install -e . --no-deps

python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("memory GiB:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
PY

