import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from realrf.runner import tune_batch_main

if __name__ == "__main__":
    raise SystemExit(tune_batch_main())
