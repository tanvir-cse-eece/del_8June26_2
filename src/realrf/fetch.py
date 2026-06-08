from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import requests
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from realrf.config import load_yaml
from realrf.selection import select_fraction, split_grouped_items, stable_rank
from realrf.storage import (
    ID_TO_SPLIT,
    H5SignalWriter,
    complex_to_windows,
    sha256_file,
    stable_group_id,
)


def _session() -> requests.Session:
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.headers["User-Agent"] = "RealRF-10/0.1 research downloader"
    return session


def download_file(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    session = _session()
    existing = target.stat().st_size if target.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    with session.get(url, stream=True, timeout=(20, 120), headers=headers) as response:
        if existing and response.status_code == 206:
            mode = "ab"
        else:
            response.raise_for_status()
            mode = "wb"
        with target.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return target


def _write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def _base_manifest(
    name: str,
    source_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": name,
        "task": source_cfg["task"],
        "record_url": source_cfg["record_url"],
        "license": source_cfg["license"],
        "citation": source_cfg["citation"],
        "seed": data_cfg["seed"],
        "requested_fraction": data_cfg["fraction"],
        "window_size": data_cfg["window_size"],
        "synthetic_data_used": False,
    }


def _split_counts(path: Path) -> dict[str, int]:
    with h5py.File(path, "r") as handle:
        counts = Counter(int(value) for value in handle["split"][:])
    return {ID_TO_SPLIT[index]: counts.get(index, 0) for index in sorted(ID_TO_SPLIT)}


def _finalize_manifest(
    manifest: dict[str, Any],
    output_path: Path,
    *,
    class_names: list[str],
    selected_units: list[str],
    available_units: int,
) -> dict[str, Any]:
    with h5py.File(output_path, "r") as handle:
        num_examples = int(handle.attrs["num_examples"])
    manifest.update(
        {
            "available_selection_units": available_units,
            "selected_selection_units": len(selected_units),
            "realized_fraction": len(selected_units) / max(available_units, 1),
            "selected_units": selected_units,
            "selected_units_sha256": hashlib.sha256("\n".join(selected_units).encode()).hexdigest(),
            "class_names": class_names,
            "num_classes": len(class_names),
            "num_examples": num_examples,
            "split_examples": _split_counts(output_path),
            "output_path": str(output_path),
            "output_sha256": sha256_file(output_path),
        }
    )
    return manifest


def prepare_wideft(
    data_cfg: dict[str, Any],
    source_cfg: dict[str, Any],
    *,
    force: bool,
) -> dict[str, Any]:
    name = "wideft"
    output = Path(data_cfg["processed_dir"]) / f"{name}.h5"
    manifest_path = Path(data_cfg["manifest_dir"]) / f"{name}.json"
    if output.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    output.unlink(missing_ok=True)

    seed = int(data_cfg["seed"])
    fraction = float(data_cfg["fraction"])
    window_size = int(data_cfg["window_size"])
    split_cfg = data_cfg["split"]

    with RemoteZip(source_cfg["archive_url"]) as archive:
        members = sorted(name for name in archive.namelist() if name.endswith(".sc16"))

        def label_for(member: str) -> str:
            return "/".join(member.split("/")[1:-1])

        selected = select_fraction(
            members,
            fraction=fraction,
            seed=seed,
            identity=lambda value: value,
            group=label_for,
        )
        assignments = split_grouped_items(
            selected,
            seed=seed,
            identity=lambda value: value,
            group=label_for,
            train_fraction=float(split_cfg["train"]),
            val_fraction=float(split_cfg["val"]),
        )
        class_names = sorted({label_for(member) for member in members})
        class_to_id = {label: index for index, label in enumerate(class_names)}

        with H5SignalWriter(
            output,
            window_size=window_size,
            class_names=class_names,
            source_name=name,
            task=source_cfg["task"],
        ) as writer:
            for index, member in enumerate(selected, start=1):
                raw = archive.read(member)
                values = np.frombuffer(raw, dtype="<i2")
                if values.size % 2:
                    values = values[:-1]
                iq = (
                    values[0::2].astype(np.float32) + 1j * values[1::2].astype(np.float32)
                ) / 32768.0
                windows = complex_to_windows(iq, window_size)
                label = label_for(member)
                writer.append(
                    windows,
                    label=class_to_id[label],
                    split=assignments[member],
                    group_id=stable_group_id(member, seed),
                )
                if index % 100 == 0 or index == len(selected):
                    print(f"[wideft] {index}/{len(selected)} selected bursts")

    manifest = _base_manifest(name, source_cfg, data_cfg)
    manifest["archive_url"] = source_cfg["archive_url"]
    manifest["archive_md5"] = source_cfg["archive_md5"]
    manifest["selection_unit"] = "burst file, stratified by device identity"
    manifest = _finalize_manifest(
        manifest,
        output,
        class_names=class_names,
        selected_units=selected,
        available_units=len(members),
    )
    _write_json(manifest, manifest_path)
    return manifest


def _ordered_split(index: int, total: int, split_cfg: dict[str, Any]) -> str:
    train_end = max(1, math.floor(total * float(split_cfg["train"])))
    val_count = max(1, math.floor(total * float(split_cfg["val"]))) if total >= 3 else 0
    val_end = min(total - 1, train_end + val_count) if total >= 3 else train_end
    if index < train_end:
        return "train"
    if index < val_end:
        return "val"
    return "test"


def prepare_inria(
    data_cfg: dict[str, Any],
    source_cfg: dict[str, Any],
    *,
    force: bool,
) -> dict[str, Any]:
    name = "inria"
    output = Path(data_cfg["processed_dir"]) / f"{name}.h5"
    manifest_path = Path(data_cfg["manifest_dir"]) / f"{name}.json"
    if output.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    output.unlink(missing_ok=True)

    seed = int(data_cfg["seed"])
    fraction = float(data_cfg["fraction"])
    window_size = int(data_cfg["window_size"])
    split_cfg = data_cfg["split"]
    selected_units: list[str] = []
    available_units = 0

    with RemoteZip(source_cfg["archive_url"]) as archive:
        members = sorted(name for name in archive.namelist() if name.lower().endswith(".bin"))
        class_names = sorted({member.split("/")[-2] for member in members})
        class_to_id = {label: index for index, label in enumerate(class_names)}

        with H5SignalWriter(
            output,
            window_size=window_size,
            class_names=class_names,
            source_name=name,
            task=source_cfg["task"],
        ) as writer:
            for member_index, member in enumerate(members, start=1):
                raw = archive.read(member)
                iq = np.frombuffer(raw, dtype="<c8")
                total_windows = iq.size // window_size
                available_units += total_windows
                candidate_indices = list(range(total_windows))
                selected_count = max(1, int(round(total_windows * fraction)))
                selected_indices = sorted(
                    sorted(
                        candidate_indices,
                        key=lambda value: (
                            stable_rank(f"{member}:{value}", seed),
                            value,
                        ),
                    )[:selected_count]
                )
                label = member.split("/")[-2]
                for order, window_index in enumerate(selected_indices):
                    start = window_index * window_size
                    window = complex_to_windows(iq[start : start + window_size], window_size)
                    identity = f"{member}#window={window_index}"
                    selected_units.append(identity)
                    writer.append(
                        window,
                        label=class_to_id[label],
                        split=_ordered_split(order, len(selected_indices), split_cfg),
                        group_id=stable_group_id(identity, seed),
                    )
                print(
                    f"[inria] {member_index}/{len(members)} captures; "
                    f"{len(selected_indices)}/{total_windows} windows"
                )

    manifest = _base_manifest(name, source_cfg, data_cfg)
    manifest["archive_url"] = source_cfg["archive_url"]
    manifest["archive_md5"] = source_cfg["archive_md5"]
    manifest["selection_unit"] = "non-overlapping I/Q window, stratified by device"
    manifest["split_note"] = (
        "Each device has one long recording; selected windows are ordered "
        "temporally before the train/validation/test split."
    )
    manifest = _finalize_manifest(
        manifest,
        output,
        class_names=class_names,
        selected_units=selected_units,
        available_units=available_units,
    )
    _write_json(manifest, manifest_path)
    return manifest


def _fkie_inventory(
    archives: list[tuple[str, Path]],
) -> tuple[list[dict[str, str]], list[str]]:
    inventory: list[dict[str, str]] = []
    class_names: set[str] = set()
    for archive_name, path in archives:
        with zipfile.ZipFile(path) as archive:
            for meta_member in sorted(
                name for name in archive.namelist() if name.endswith(".sigmf-meta")
            ):
                metadata = json.loads(archive.read(meta_member))
                annotation = metadata["annotations"][0]
                label = str(annotation["core:label"])
                data_member = meta_member.removesuffix(".sigmf-meta") + ".sigmf-data"
                if data_member not in archive.namelist():
                    raise FileNotFoundError(f"Missing SigMF data member for {meta_member}")
                inventory.append(
                    {
                        "archive": archive_name,
                        "meta": meta_member,
                        "data": data_member,
                        "label": label,
                    }
                )
                class_names.add(label)
    return inventory, sorted(class_names)


def prepare_fkie(
    data_cfg: dict[str, Any],
    source_cfg: dict[str, Any],
    *,
    force: bool,
) -> dict[str, Any]:
    name = "fkie"
    output = Path(data_cfg["processed_dir"]) / f"{name}.h5"
    manifest_path = Path(data_cfg["manifest_dir"]) / f"{name}.json"
    if output.exists() and manifest_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    output.unlink(missing_ok=True)

    seed = int(data_cfg["seed"])
    fraction = float(data_cfg["fraction"])
    window_size = int(data_cfg["window_size"])
    split_cfg = data_cfg["split"]
    archive_root = Path(data_cfg["archive_dir"]) / name
    archives: list[tuple[str, Path]] = []
    for archive_cfg in source_cfg["archives"]:
        target = archive_root / f"{archive_cfg['name']}.zip"
        print(f"[fkie] downloading/checking {archive_cfg['name']}")
        download_file(archive_cfg["url"], target)
        if not zipfile.is_zipfile(target):
            raise zipfile.BadZipFile(f"Invalid archive: {target}")
        archives.append((archive_cfg["name"], target))

    inventory, class_names = _fkie_inventory(archives)

    def identity(item: dict[str, str]) -> str:
        return f"{item['archive']}:{item['data']}"

    selected = select_fraction(
        inventory,
        fraction=fraction,
        seed=seed,
        identity=identity,
        group=lambda item: item["label"],
    )
    assignments = split_grouped_items(
        selected,
        seed=seed,
        identity=identity,
        group=lambda item: item["label"],
        train_fraction=float(split_cfg["train"]),
        val_fraction=float(split_cfg["val"]),
    )
    class_to_id = {label: index for index, label in enumerate(class_names)}
    selected_by_archive: dict[str, list[dict[str, str]]] = {}
    for item in selected:
        selected_by_archive.setdefault(item["archive"], []).append(item)

    with H5SignalWriter(
        output,
        window_size=window_size,
        class_names=class_names,
        source_name=name,
        task=source_cfg["task"],
    ) as writer:
        for archive_name, path in archives:
            items = selected_by_archive.get(archive_name, [])
            with zipfile.ZipFile(path) as archive:
                for index, item in enumerate(items, start=1):
                    metadata = json.loads(archive.read(item["meta"]))
                    annotation = metadata["annotations"][0]
                    iq = np.frombuffer(archive.read(item["data"]), dtype="<c8")
                    start = int(annotation.get("core:sample_start", 0))
                    count = int(annotation.get("core:sample_count", iq.size - start))
                    iq = iq[start : start + count]
                    windows = complex_to_windows(iq, window_size)
                    item_id = identity(item)
                    writer.append(
                        windows,
                        label=class_to_id[item["label"]],
                        split=assignments[item_id],
                        group_id=stable_group_id(item_id, seed),
                    )
                    if index % 25 == 0 or index == len(items):
                        print(f"[fkie:{archive_name}] {index}/{len(items)} bursts")

    selected_ids = sorted(identity(item) for item in selected)
    manifest = _base_manifest(name, source_cfg, data_cfg)
    manifest["archive_urls"] = {item["name"]: item["url"] for item in source_cfg["archives"]}
    manifest["excluded_archive"] = "synthetic.zip"
    manifest["selection_unit"] = "SigMF burst, stratified by protocol label"
    manifest = _finalize_manifest(
        manifest,
        output,
        class_names=class_names,
        selected_units=selected_ids,
        available_units=len(inventory),
    )
    _write_json(manifest, manifest_path)
    return manifest


PREPARERS = {
    "wideft": prepare_wideft,
    "inria": prepare_inria,
    "fkie": prepare_fkie,
}


def fetch_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare deterministic real RF subsets")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", nargs="*", choices=sorted(PREPARERS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    data_cfg = load_yaml(args.config)
    selected_sources = args.sources or [
        name for name, cfg in data_cfg["sources"].items() if cfg.get("enabled", False)
    ]
    if not selected_sources:
        raise ValueError("No enabled data sources")

    Path(data_cfg["processed_dir"]).mkdir(parents=True, exist_ok=True)
    Path(data_cfg["manifest_dir"]).mkdir(parents=True, exist_ok=True)
    Path(data_cfg["archive_dir"]).mkdir(parents=True, exist_ok=True)

    for source_name in selected_sources:
        source_cfg = data_cfg["sources"][source_name]
        manifest = PREPARERS[source_name](data_cfg, source_cfg, force=args.force)
        print(
            f"[{source_name}] examples={manifest['num_examples']} "
            f"fraction={manifest['realized_fraction']:.6f}"
        )
    return 0


def verify_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify prepared RealRF HDF5 files")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", nargs="*", choices=sorted(PREPARERS))
    args = parser.parse_args(argv)
    data_cfg = load_yaml(args.config)
    selected_sources = args.sources or [
        name for name, cfg in data_cfg["sources"].items() if cfg.get("enabled", False)
    ]

    failures: list[str] = []
    for source_name in selected_sources:
        path = Path(data_cfg["processed_dir"]) / f"{source_name}.h5"
        manifest_path = Path(data_cfg["manifest_dir"]) / f"{source_name}.json"
        if not path.exists() or not manifest_path.exists():
            failures.append(f"{source_name}: missing HDF5 or manifest")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_hash = sha256_file(path)
        if actual_hash != manifest["output_sha256"]:
            failures.append(f"{source_name}: SHA-256 mismatch")
            continue
        with h5py.File(path, "r") as handle:
            rows = handle["iq"].shape[0]
            if rows != handle["label"].shape[0] or rows != handle["split"].shape[0]:
                failures.append(f"{source_name}: inconsistent dataset lengths")
                continue
            sample_rows = np.linspace(0, rows - 1, min(rows, 32), dtype=int)
            if rows and not np.isfinite(handle["iq"][sample_rows]).all():
                failures.append(f"{source_name}: non-finite sample values")
                continue
        print(f"[{source_name}] verified {rows} examples, sha256={actual_hash[:12]}...")

    if failures:
        raise RuntimeError("; ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(fetch_main())
