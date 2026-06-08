# RealRF-10

RealRF-10 is a real-capture-only benchmark and training pipeline for
communication-signal representation learning. It prepares deterministic 10%
subsets from three independent public sources, trains a shared
spectral-temporal encoder with source-specific heads, and exports all metrics
without requiring a hosted experiment service.

The project is designed for a two-stage Lightning AI workflow:

1. Use a CPU Studio to fetch and prepare data.
2. Switch the same Studio to an NVIDIA L4, tune the physical batch size, train,
   and evaluate.

No synthetic dataset is downloaded or generated. The Fraunhofer source has a
separate synthetic archive; this code intentionally excludes it.

## Research Scope

The proposed paper direction is:

> **RealRF-10: Data-Efficient Multi-Source Spectral-Temporal Learning for
> Communication-Signal Recognition from Real RF Captures**

The benchmark covers:

- WIDEFT: WiFi/Bluetooth device fingerprinting.
- INRIA PLA: 2.4 GHz raw-I/Q physical-layer device authentication.
- Fraunhofer FKIE: real drone and wireless-protocol signal recognition.

The code does not invent results. The manuscript contains explicit result
placeholders that must be filled from the exported L4 runs.

## Lightning AI: CPU Data Stage

```bash
python -m pip install -r requirements-data.txt
python -m pip install -e . --no-deps
python scripts/fetch_data.py --config configs/data/real_rf_10pct.yaml
python scripts/verify_data.py --config configs/data/real_rf_10pct.yaml
```

Prepared files are written under `data/processed/`. Keep the Studio storage
mounted when switching hardware.

## Lightning AI: L4 GPU Stage

Lightning AI images normally include a CUDA-enabled PyTorch build. Preserve
that build and install the remaining packages:

```bash
python -m pip install -r requirements-lightning.txt
python -m pip install -e . --no-deps
python scripts/tune_batch_size.py --config configs/train/l4.yaml
python scripts/train.py --config configs/train/l4.yaml
```

The tuner tests real batches with BF16 forward/backward passes and writes
`artifacts/l4_batch_size.json`. Training automatically uses that result.

Evaluate an existing checkpoint:

```bash
python scripts/evaluate.py \
  --config configs/train/l4.yaml \
  --checkpoint runs/<run-name>/checkpoints/best.ckpt
```

## Local Laptop Smoke Test

Use Python 3.11, not the machine's Python 3.14 installation:

```powershell
uv sync --python 3.11 --extra dev
uv run python scripts/fetch_data.py `
  --config configs/data/real_rf_10pct.yaml `
  --sources fkie
uv run python scripts/train.py --config configs/train/cpu_smoke.yaml
```

If `uv` is not installed on the local Windows PATH but this repository's
`.venv` exists, use the direct interpreter:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_data.py --config configs\data\real_rf_10pct.yaml --sources fkie
.\.venv\Scripts\python.exe scripts\train.py --config configs\train\cpu_smoke.yaml --run-dir runs\cpu_smoke_live
```

The CPU smoke configuration uses a small batch, zero worker processes, one
epoch, and bounded batches to fit a 12 GB RAM laptop.

## Outputs

Every run is self-contained:

- `metrics.csv`: Lightning CSV logger history.
- `events.out.tfevents...`: local TensorBoard logs.
- `test_metrics.json`: final metrics by source.
- `test_predictions.csv.gz`: labels, predictions, and confidence.
- `gpu_metrics.csv`: memory, utilization, power, and throughput samples.
- `resolved_config.yaml`: exact run configuration.
- `environment.json`: Python, PyTorch, CUDA, and GPU details.

See [docs/data_sources.md](docs/data_sources.md) and
[paper/experiment_plan.md](paper/experiment_plan.md) before making paper
claims.
"# del_8June26_2" 
"# del_8June26_2" 
"# del_8June26_2" 
