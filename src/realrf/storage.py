from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}
ID_TO_SPLIT = {value: key for key, value in SPLIT_TO_ID.items()}


class H5SignalWriter:
    def __init__(
        self,
        path: str | Path,
        *,
        window_size: int,
        class_names: list[str],
        source_name: str,
        task: str,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = h5py.File(self.path, "w", libver="latest")
        chunk_rows = 64
        self.iq = self.handle.create_dataset(
            "iq",
            shape=(0, 2, window_size),
            maxshape=(None, 2, window_size),
            chunks=(chunk_rows, 2, window_size),
            dtype=np.float16,
        )
        self.labels = self.handle.create_dataset(
            "label", shape=(0,), maxshape=(None,), chunks=(4096,), dtype=np.int32
        )
        self.splits = self.handle.create_dataset(
            "split", shape=(0,), maxshape=(None,), chunks=(4096,), dtype=np.uint8
        )
        self.groups = self.handle.create_dataset(
            "group_id", shape=(0,), maxshape=(None,), chunks=(4096,), dtype=np.uint64
        )
        self.handle.attrs["source_name"] = source_name
        self.handle.attrs["task"] = task
        self.handle.attrs["window_size"] = window_size
        self.handle.attrs["class_names_json"] = json.dumps(class_names)
        self.count = 0

    def append(
        self,
        windows: np.ndarray,
        *,
        label: int,
        split: str,
        group_id: int,
    ) -> None:
        if windows.ndim != 3 or windows.shape[1] != 2:
            raise ValueError(f"Expected [N,2,L] windows, got {windows.shape}")
        rows = windows.shape[0]
        if rows == 0:
            return
        start = self.count
        end = start + rows
        for dataset in (self.iq, self.labels, self.splits, self.groups):
            dataset.resize((end, *dataset.shape[1:]))
        self.iq[start:end] = windows.astype(np.float16, copy=False)
        self.labels[start:end] = label
        self.splits[start:end] = SPLIT_TO_ID[split]
        self.groups[start:end] = group_id
        self.count = end

    def close(self) -> None:
        self.handle.attrs["num_examples"] = self.count
        self.handle.flush()
        self.handle.close()

    def __enter__(self) -> H5SignalWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def complex_to_windows(samples: np.ndarray, window_size: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.complex64)
    if samples.size == 0:
        return np.empty((0, 2, window_size), dtype=np.float32)
    if samples.size < window_size:
        padded = np.zeros(window_size, dtype=np.complex64)
        padded[: samples.size] = samples
        samples = padded
    count = samples.size // window_size
    samples = samples[: count * window_size].reshape(count, window_size)
    return np.stack((samples.real, samples.imag), axis=1).astype(np.float32)


def stable_group_id(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
