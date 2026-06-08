from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from realrf.storage import SPLIT_TO_ID


class H5SourceDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, path: Path, split: str, source_id: int) -> None:
        self.path = path
        self.source_id = source_id
        self._handle: h5py.File | None = None
        with h5py.File(path, "r") as handle:
            split_values = handle["split"][:]
            self.indices = np.flatnonzero(split_values == SPLIT_TO_ID[split]).astype(np.int64)
            self.labels = handle["label"][self.indices].astype(np.int64)
            self.class_names = json.loads(handle.attrs["class_names_json"])
            self.task = str(handle.attrs["task"])
            self.source_name = str(handle.attrs["source_name"])

    def __len__(self) -> int:
        return len(self.indices)

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r", swmr=True)
        return self._handle

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        row = int(self.indices[item])
        handle = self._file()
        iq = torch.from_numpy(handle["iq"][row].astype(np.float32))
        return {
            "iq": iq,
            "label": torch.tensor(int(handle["label"][row]), dtype=torch.long),
            "source": torch.tensor(self.source_id, dtype=torch.long),
        }

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class RealRFDataModule(LightningDataModule):
    def __init__(
        self,
        *,
        processed_dir: str | Path,
        sources: list[str],
        batch_size: int,
        num_workers: int,
        prefetch_factor: int = 2,
        persistent_workers: bool = True,
        balance_classes: bool = True,
    ) -> None:
        super().__init__()
        self.processed_dir = Path(processed_dir)
        self.sources = sources
        self.batch_size = int(batch_size)
        self.num_workers = self._resolve_workers(num_workers)
        self.prefetch_factor = int(prefetch_factor)
        self.persistent_workers = bool(persistent_workers and self.num_workers > 0)
        self.balance_classes = balance_classes
        self.train_dataset: ConcatDataset | None = None
        self.val_dataset: ConcatDataset | None = None
        self.test_dataset: ConcatDataset | None = None
        self.train_parts: list[H5SourceDataset] = []
        self.val_parts: list[H5SourceDataset] = []
        self.test_parts: list[H5SourceDataset] = []
        self.class_names: dict[str, list[str]] = {}
        self.tasks: dict[str, str] = {}

    @staticmethod
    def _resolve_workers(value: int) -> int:
        if value >= 0:
            return value
        return min(8, max(1, (os.cpu_count() or 2) - 1))

    @property
    def class_counts(self) -> dict[str, int]:
        return {source: len(names) for source, names in self.class_names.items()}

    def setup(self, stage: str | None = None) -> None:
        if self.train_dataset is not None:
            return
        paths = [self.processed_dir / f"{source}.h5" for source in self.sources]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Prepared data is missing. Run scripts/fetch_data.py first: " + ", ".join(missing)
            )

        for source_id, (source, path) in enumerate(zip(self.sources, paths, strict=True)):
            train_part = H5SourceDataset(path, "train", source_id)
            val_part = H5SourceDataset(path, "val", source_id)
            test_part = H5SourceDataset(path, "test", source_id)
            self.train_parts.append(train_part)
            self.val_parts.append(val_part)
            self.test_parts.append(test_part)
            self.class_names[source] = train_part.class_names
            self.tasks[source] = train_part.task

        self.train_dataset = ConcatDataset(self.train_parts)
        self.val_dataset = ConcatDataset(self.val_parts)
        self.test_dataset = ConcatDataset(self.test_parts)

    def _loader_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": self.persistent_workers,
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
        return kwargs

    def _balanced_sampler(self) -> WeightedRandomSampler:
        weights: list[float] = []
        for part in self.train_parts:
            counts = np.bincount(part.labels, minlength=len(part.class_names))
            source_class_count = max(len(part.class_names), 1)
            for label in part.labels:
                weights.append(1.0 / (source_class_count * max(int(counts[label]), 1)))
        return WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before requesting a dataloader")
        kwargs = self._loader_kwargs()
        if self.balance_classes:
            return DataLoader(
                self.train_dataset,
                sampler=self._balanced_sampler(),
                drop_last=True,
                **kwargs,
            )
        return DataLoader(self.train_dataset, shuffle=True, drop_last=True, **kwargs)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before requesting a dataloader")
        return DataLoader(self.val_dataset, shuffle=False, drop_last=False, **self._loader_kwargs())

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("Call setup() before requesting a dataloader")
        return DataLoader(
            self.test_dataset, shuffle=False, drop_last=False, **self._loader_kwargs()
        )

    def teardown(self, stage: str | None = None) -> None:
        for part in self.train_parts + self.val_parts + self.test_parts:
            part.close()
