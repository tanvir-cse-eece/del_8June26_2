from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from realrf.callbacks import GPUThroughputCallback
from realrf.config import load_yaml, save_yaml
from realrf.data import RealRFDataModule
from realrf.module import RealRFModule


def _enabled_sources(data_cfg: dict[str, Any], train_cfg: dict[str, Any]) -> list[str]:
    configured = train_cfg.get("data", {}).get("sources")
    if configured:
        return list(configured)
    return [
        name for name, source_cfg in data_cfg["sources"].items() if source_cfg.get("enabled", False)
    ]


def _batch_size(train_cfg: dict[str, Any]) -> int:
    fallback = int(train_cfg["data"]["batch_size"])
    tune_path = train_cfg.get("batch_tune_file")
    if not tune_path:
        return fallback
    path = Path(tune_path)
    if not path.exists():
        return fallback
    result = json.loads(path.read_text(encoding="utf-8"))
    return int(result["selected_batch_size"])


def build_datamodule(
    train_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    *,
    batch_size: int | None = None,
) -> RealRFDataModule:
    data_options = train_cfg["data"]
    return RealRFDataModule(
        processed_dir=data_cfg["processed_dir"],
        sources=_enabled_sources(data_cfg, train_cfg),
        batch_size=batch_size or _batch_size(train_cfg),
        num_workers=int(data_options["num_workers"]),
        prefetch_factor=int(data_options.get("prefetch_factor", 2)),
        persistent_workers=bool(data_options.get("persistent_workers", True)),
        balance_classes=bool(data_options.get("balance_classes", True)),
    )


def _resolved_optimizer_cfg(train_cfg: dict[str, Any], batch_size: int) -> dict[str, Any]:
    optimizer_cfg = dict(train_cfg["optimizer"])
    scaled_lr = float(optimizer_cfg["base_lr"]) * (
        batch_size / float(optimizer_cfg["reference_batch_size"])
    )
    optimizer_cfg["lr"] = min(scaled_lr, float(optimizer_cfg["max_lr"]))
    return optimizer_cfg


def _environment() -> dict[str, Any]:
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "lightning": L.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        result["gpu_name"] = torch.cuda.get_device_name(0)
        result["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return result


def _trainer_kwargs(train_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = train_cfg["trainer"]
    keys = (
        "accelerator",
        "devices",
        "precision",
        "max_epochs",
        "gradient_clip_val",
        "accumulate_grad_batches",
        "deterministic",
        "benchmark",
        "log_every_n_steps",
        "check_val_every_n_epoch",
        "limit_train_batches",
        "limit_val_batches",
        "limit_test_batches",
    )
    return {key: cfg[key] for key in keys if key in cfg}


def train_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train RealRF-10")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir")
    args = parser.parse_args(argv)

    train_cfg = load_yaml(args.config)
    data_cfg = load_yaml(train_cfg["data_config"])
    batch_size = _batch_size(train_cfg)
    run_dir = (
        Path(args.run_dir) if args.run_dir else Path(train_cfg["run_root"]) / train_cfg["run_name"]
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    L.seed_everything(int(train_cfg["seed"]), workers=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = bool(train_cfg["trainer"].get("benchmark", False))

    data_module = build_datamodule(train_cfg, data_cfg, batch_size=batch_size)
    data_module.setup("fit")
    optimizer_cfg = _resolved_optimizer_cfg(train_cfg, batch_size)
    model = RealRFModule(
        source_names=data_module.sources,
        class_counts=data_module.class_counts,
        class_names=data_module.class_names,
        model_cfg=train_cfg["model"],
        loss_cfg=train_cfg["loss"],
        optimizer_cfg=optimizer_cfg,
        run_dir=run_dir,
    )

    resolved = dict(train_cfg)
    resolved["data"] = dict(train_cfg["data"])
    resolved["data"]["batch_size"] = batch_size
    resolved["optimizer"] = optimizer_cfg
    resolved["sources"] = data_module.sources
    save_yaml(resolved, run_dir / "resolved_config.yaml")
    (run_dir / "environment.json").write_text(
        json.dumps(_environment(), indent=2, sort_keys=True), encoding="utf-8"
    )

    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="best-{epoch:02d}-{step}",
        monitor="val/mean_macro_f1",
        mode="max",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [
        checkpoint,
        EarlyStopping(
            monitor="val/mean_macro_f1",
            mode="max",
            patience=int(train_cfg["trainer"]["early_stopping_patience"]),
        ),
        LearningRateMonitor(logging_interval="step"),
        GPUThroughputCallback(
            run_dir, every_n_steps=int(train_cfg["trainer"]["log_every_n_steps"])
        ),
    ]
    loggers = [
        CSVLogger(save_dir=str(run_dir), name="", version=""),
        TensorBoardLogger(save_dir=str(run_dir), name="tensorboard", version=""),
    ]
    trainer = L.Trainer(
        default_root_dir=run_dir,
        callbacks=callbacks,
        logger=loggers,
        enable_progress_bar=bool(train_cfg["trainer"].get("enable_progress_bar", False)),
        **_trainer_kwargs(train_cfg),
    )
    trainer.fit(model, datamodule=data_module)
    trainer.test(model, datamodule=data_module, ckpt_path="best")
    print(f"Run complete: {run_dir}")
    print(f"Best checkpoint: {checkpoint.best_model_path}")
    return 0


def tune_batch_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tune RealRF batch size on the active GPU")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Batch tuning requires an active CUDA GPU")

    train_cfg = load_yaml(args.config)
    data_cfg = load_yaml(train_cfg["data_config"])
    tuner_cfg = train_cfg["batch_tuner"]
    candidates = [int(value) for value in tuner_cfg["candidates"]]
    results: list[dict[str, Any]] = []
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    for candidate in candidates:
        print(f"[batch-tuner] testing batch_size={candidate}")
        data_module = build_datamodule(train_cfg, data_cfg, batch_size=candidate)
        data_module.setup("fit")
        loader = data_module.train_dataloader()
        try:
            batch = next(iter(loader))
        except StopIteration:
            print(f"[batch-tuner] dataset is smaller than batch_size={candidate}")
            break

        optimizer_cfg = _resolved_optimizer_cfg(train_cfg, candidate)
        model = RealRFModule(
            source_names=data_module.sources,
            class_counts=data_module.class_counts,
            class_names=data_module.class_names,
            model_cfg=train_cfg["model"],
            loss_cfg=train_cfg["loss"],
            optimizer_cfg=optimizer_cfg,
            run_dir=Path("artifacts") / "batch_tuner",
            enable_compile=False,
        ).cuda()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=optimizer_cfg["lr"],
            weight_decay=optimizer_cfg["weight_decay"],
            fused=True,
        )
        batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        completed = 0
        start = time.perf_counter()
        try:
            total_steps = int(tuner_cfg["warmup_steps"]) + int(tuner_cfg["measure_steps"])
            for step in range(total_steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model.compute_training_loss(batch)
                loss.backward()
                optimizer.step()
                if step == int(tuner_cfg["warmup_steps"]) - 1:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    completed = 0
                    torch.cuda.reset_peak_memory_stats()
                elif step >= int(tuner_cfg["warmup_steps"]):
                    completed += 1
            torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - start, 1e-9)
            peak = torch.cuda.max_memory_allocated()
            result = {
                "batch_size": candidate,
                "peak_memory_gb": peak / 1024**3,
                "memory_fraction": peak / total_memory,
                "samples_per_second": candidate * completed / elapsed,
                "status": "ok",
            }
            results.append(result)
            print(json.dumps(result, indent=2))
            if result["memory_fraction"] > float(tuner_cfg["max_memory_fraction"]):
                break
        except torch.cuda.OutOfMemoryError:
            results.append({"batch_size": candidate, "status": "oom"})
            print(f"[batch-tuner] OOM at batch_size={candidate}")
            break
        finally:
            data_module.teardown("fit")
            del model, optimizer, batch, loader, data_module
            torch.cuda.empty_cache()

    successful = [
        result
        for result in results
        if result["status"] == "ok"
        and result["memory_fraction"] <= float(tuner_cfg["max_memory_fraction"])
    ]
    if not successful:
        raise RuntimeError("No batch-size candidate completed within the memory limit")
    largest = max(result["batch_size"] for result in successful)
    safe_limit = largest * float(tuner_cfg["safety_factor"])
    safe_candidates = [result for result in successful if result["batch_size"] <= safe_limit]
    selected = max(safe_candidates or successful, key=lambda result: result["batch_size"])
    output = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": total_memory / 1024**3,
        "selected_batch_size": selected["batch_size"],
        "selection_reason": "largest measured batch after configured memory safety factor",
        "results": results,
    }
    output_path = Path(train_cfg["batch_tune_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Selected batch size: {selected['batch_size']}")
    print(f"Wrote: {output_path}")
    return 0


def evaluate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a RealRF checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir")
    args = parser.parse_args(argv)

    train_cfg = load_yaml(args.config)
    data_cfg = load_yaml(train_cfg["data_config"])
    checkpoint_path = Path(args.checkpoint)
    run_dir = Path(args.run_dir) if args.run_dir else checkpoint_path.parent.parent
    model = RealRFModule.load_from_checkpoint(
        checkpoint_path,
        map_location="cpu",
        run_dir=run_dir,
    )
    train_cfg["data"]["sources"] = list(model.hparams["source_names"])
    data_module = build_datamodule(train_cfg, data_cfg)
    trainer_options = _trainer_kwargs(train_cfg)
    trainer_options.pop("max_epochs", None)
    trainer_options.pop("limit_train_batches", None)
    trainer = L.Trainer(
        default_root_dir=run_dir,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=bool(train_cfg["trainer"].get("enable_progress_bar", False)),
        **trainer_options,
    )
    trainer.test(model, datamodule=data_module)
    return 0
