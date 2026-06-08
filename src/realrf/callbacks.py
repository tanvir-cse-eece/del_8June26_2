from __future__ import annotations

import csv
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch
from lightning import Callback, LightningModule, Trainer


class GPUThroughputCallback(Callback):
    def __init__(self, run_dir: str | Path, every_n_steps: int = 10) -> None:
        super().__init__()
        self.path = Path(run_dir) / "gpu_metrics.csv"
        self.every_n_steps = every_n_steps
        self.last_time: float | None = None
        self.handle: Any = None
        self.nvml: Any = None

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(
                    (
                        "step",
                        "epoch",
                        "samples_per_second",
                        "memory_allocated_gb",
                        "memory_reserved_gb",
                        "gpu_utilization_percent",
                        "memory_utilization_percent",
                        "power_watts",
                    )
                )
        if torch.cuda.is_available():
            try:
                import pynvml

                pynvml.nvmlInit()
                self.nvml = pynvml
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                self.nvml = None
                self.handle = None

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.last_time = time.perf_counter()

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if trainer.global_step % self.every_n_steps or self.last_time is None:
            return
        elapsed = max(time.perf_counter() - self.last_time, 1e-9)
        batch_size = len(batch["iq"])
        allocated = reserved = utilization = memory_utilization = power = 0.0
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
        if self.nvml is not None and self.handle is not None:
            try:
                rates = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)
                utilization = float(rates.gpu)
                memory_utilization = float(rates.memory)
                power = self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            except Exception:
                pass
        row = (
            trainer.global_step,
            trainer.current_epoch,
            batch_size / elapsed,
            allocated,
            reserved,
            utilization,
            memory_utilization,
            power,
        )
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(row)
        pl_module.log("perf/samples_per_second", batch_size / elapsed, on_step=True)
        if torch.cuda.is_available():
            pl_module.log("gpu/memory_allocated_gb", allocated, on_step=True)
            pl_module.log("gpu/utilization_percent", utilization, on_step=True)

    def teardown(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if self.nvml is not None:
            with suppress(Exception):
                self.nvml.nvmlShutdown()
