from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from realrf.config import load_yaml, save_yaml
from realrf.runner import train_main

EXPERIMENTS = {
    "stemrf": {},
    "time_only": {"model": {"branch_mode": "time"}},
    "frequency_only": {"model": {"branch_mode": "frequency"}},
    "no_contrastive": {"loss": {"contrastive_weight": 0.0}},
    "time_cnn": {"model": {"name": "time_cnn", "branch_mode": "time"}},
}


def merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the RealRF paper ablation matrix")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--experiments",
        nargs="*",
        choices=sorted(EXPERIMENTS),
        default=list(EXPERIMENTS),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base = load_yaml(args.config)
    generated_dir = Path("artifacts") / "matrix_configs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    for name in args.experiments:
        config = merge(base, EXPERIMENTS[name])
        config["run_name"] = f"{base['run_name']}_{name}"
        path = generated_dir / f"{name}.yaml"
        save_yaml(config, path)
        command = f"python scripts/train.py --config {path.as_posix()}"
        print(command)
        if not args.dry_run:
            train_main(["--config", str(path)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
