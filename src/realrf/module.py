from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any

import torch
from lightning import LightningModule
from torch import nn
from torch.nn import functional as F
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassCalibrationError,
    MulticlassF1Score,
)

from realrf.models import build_encoder


def supervised_contrastive_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    features = F.normalize(torch.cat((first, second), dim=0), dim=-1)
    labels = torch.cat((labels, labels), dim=0)
    logits = features @ features.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(logits.shape[0], device=logits.device, dtype=torch.bool)
    positive_mask = labels[:, None].eq(labels[None, :]) & ~self_mask
    exp_logits = torch.exp(logits) * ~self_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_count = positive_mask.sum(dim=1).clamp_min(1)
    mean_log_prob = (positive_mask * log_prob).sum(dim=1) / positive_count
    return -mean_log_prob.mean()


class RealRFModule(LightningModule):
    def __init__(
        self,
        *,
        source_names: list[str],
        class_counts: dict[str, int],
        class_names: dict[str, list[str]],
        model_cfg: dict[str, Any],
        loss_cfg: dict[str, Any],
        optimizer_cfg: dict[str, Any],
        run_dir: str | Path,
        enable_compile: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "source_names": source_names,
                "class_counts": class_counts,
                "class_names": class_names,
                "model_cfg": model_cfg,
                "loss_cfg": loss_cfg,
                "optimizer_cfg": optimizer_cfg,
                "run_dir": str(run_dir),
                "enable_compile": enable_compile,
            }
        )
        self.source_names = source_names
        self.class_counts = class_counts
        self.class_names = class_names
        self.model_cfg = model_cfg
        self.loss_cfg = loss_cfg
        self.optimizer_cfg = optimizer_cfg
        self.run_dir = Path(run_dir)
        self.encoder = build_encoder(model_cfg)
        if enable_compile and bool(model_cfg.get("compile", False)):
            try:
                torch._dynamo.config.suppress_errors = True
                self.encoder = torch.compile(
                    self.encoder,
                    mode=str(model_cfg.get("compile_mode", "default")),
                )
            except Exception as error:
                print(f"torch.compile unavailable; continuing eagerly: {error}")
        embedding_dim = int(model_cfg["embedding_dim"])
        projection_dim = int(model_cfg["projection_dim"])
        self.heads = nn.ModuleDict(
            {source: nn.Linear(embedding_dim, class_counts[source]) for source in source_names}
        )
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, projection_dim),
        )
        self.val_metrics = self._build_metrics()
        self.test_metrics = self._build_metrics()
        self.test_rows: list[tuple[str, int, int, float]] = []

    def _build_metrics(self) -> nn.ModuleDict:
        collections = {}
        for source in self.source_names:
            num_classes = self.class_counts[source]
            collections[source] = MetricCollection(
                {
                    "accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro"),
                    "balanced_accuracy": MulticlassAccuracy(
                        num_classes=num_classes, average="macro"
                    ),
                    "macro_f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
                    "weighted_f1": MulticlassF1Score(num_classes=num_classes, average="weighted"),
                    "ece": MulticlassCalibrationError(
                        num_classes=num_classes, n_bins=15, norm="l1"
                    ),
                }
            )
        return nn.ModuleDict(collections)

    @staticmethod
    def normalize_iq(x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=-1, keepdim=True)
        rms = x.square().mean(dim=(1, 2), keepdim=True).sqrt()
        return (x / rms.clamp_min(1e-5)).clamp(-8.0, 8.0)

    @staticmethod
    def augment_iq(x: torch.Tensor) -> torch.Tensor:
        batch_size, _, length = x.shape
        angle = torch.rand(batch_size, 1, 1, device=x.device) * (2 * math.pi)
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        in_phase, quadrature = x[:, 0:1], x[:, 1:2]
        rotated = torch.cat(
            (
                in_phase * cosine - quadrature * sine,
                in_phase * sine + quadrature * cosine,
            ),
            dim=1,
        )
        max_shift = max(1, length // 32)
        shifts = torch.randint(-max_shift, max_shift + 1, (batch_size,), device=x.device)
        base = torch.arange(length, device=x.device)[None, :]
        indices = (base - shifts[:, None]) % length
        return torch.gather(rotated, 2, indices[:, None, :].expand(-1, 2, -1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.normalize_iq(x))

    def _classification_loss(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        sources: torch.Tensor,
    ) -> torch.Tensor:
        total = embeddings.new_zeros(())
        count = 0
        for source_id, source_name in enumerate(self.source_names):
            mask = sources == source_id
            if not mask.any():
                continue
            logits = self.heads[source_name](embeddings[mask])
            examples = int(mask.sum())
            total = total + F.cross_entropy(logits, labels[mask]) * examples
            count += examples
        return total / max(count, 1)

    def compute_training_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.normalize_iq(batch["iq"])
        first = self.augment_iq(x)
        second = self.augment_iq(x)
        first_embeddings = self.encoder(first)
        second_embeddings = self.encoder(second)
        classification = 0.5 * (
            self._classification_loss(first_embeddings, batch["label"], batch["source"])
            + self._classification_loss(second_embeddings, batch["label"], batch["source"])
        )
        global_labels = batch["source"] * 100_000 + batch["label"]
        contrastive = supervised_contrastive_loss(
            self.projector(first_embeddings),
            self.projector(second_embeddings),
            global_labels,
            float(self.loss_cfg["temperature"]),
        )
        loss = classification + float(self.loss_cfg["contrastive_weight"]) * contrastive
        return loss, {
            "classification_loss": classification.detach(),
            "contrastive_loss": contrastive.detach(),
        }

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, parts = self.compute_training_loss(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=len(batch["iq"]))
        self.log(
            "train/classification_loss",
            parts["classification_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["iq"]),
        )
        self.log(
            "train/contrastive_loss",
            parts["contrastive_loss"],
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["iq"]),
        )
        return loss

    def _evaluation_step(
        self,
        batch: dict[str, torch.Tensor],
        *,
        stage: str,
    ) -> torch.Tensor:
        embeddings = self.encode(batch["iq"])
        loss = self._classification_loss(embeddings, batch["label"], batch["source"])
        metrics = self.val_metrics if stage == "val" else self.test_metrics
        for source_id, source_name in enumerate(self.source_names):
            mask = batch["source"] == source_id
            if not mask.any():
                continue
            logits = self.heads[source_name](embeddings[mask])
            probabilities = logits.softmax(dim=-1)
            metrics[source_name].update(probabilities, batch["label"][mask])
            if stage == "test":
                confidence, predictions = probabilities.max(dim=-1)
                self.test_rows.extend(
                    (
                        source_name,
                        int(label),
                        int(prediction),
                        float(score),
                    )
                    for label, prediction, score in zip(
                        batch["label"][mask].detach().cpu(),
                        predictions.detach().cpu(),
                        confidence.detach().cpu(),
                        strict=True,
                    )
                )
        self.log(f"{stage}/loss", loss, on_epoch=True, batch_size=len(batch["iq"]))
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._evaluation_step(batch, stage="val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._evaluation_step(batch, stage="test")

    def _log_metric_collections(
        self, collections: nn.ModuleDict, stage: str
    ) -> dict[str, dict[str, float]]:
        output: dict[str, dict[str, float]] = {}
        macro_f1_values: list[torch.Tensor] = []
        for source_name in self.source_names:
            computed = collections[source_name].compute()
            output[source_name] = {}
            for metric_name, value in computed.items():
                self.log(
                    f"{stage}/{source_name}/{metric_name}",
                    value,
                    prog_bar=metric_name == "macro_f1",
                )
                output[source_name][metric_name] = float(value.detach().cpu())
            macro_f1_values.append(computed["macro_f1"])
            collections[source_name].reset()
        if macro_f1_values:
            mean_macro_f1 = torch.stack(macro_f1_values).mean()
            self.log(f"{stage}/mean_macro_f1", mean_macro_f1, prog_bar=True)
            output["aggregate"] = {"mean_macro_f1": float(mean_macro_f1.detach().cpu())}
        return output

    def on_validation_epoch_end(self) -> None:
        self._log_metric_collections(self.val_metrics, "val")

    def on_test_epoch_start(self) -> None:
        self.test_rows.clear()

    def on_test_epoch_end(self) -> None:
        metrics = self._log_metric_collections(self.test_metrics, "test")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True)
        with gzip.open(
            self.run_dir / "test_predictions.csv.gz", "wt", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(("source", "label", "prediction", "confidence"))
            writer.writerows(self.test_rows)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer_kwargs = {
            "lr": float(self.optimizer_cfg["lr"]),
            "weight_decay": float(self.optimizer_cfg["weight_decay"]),
        }
        try:
            optimizer = torch.optim.AdamW(
                self.parameters(),
                fused=torch.cuda.is_available(),
                **optimizer_kwargs,
            )
        except (RuntimeError, TypeError):
            optimizer = torch.optim.AdamW(self.parameters(), **optimizer_kwargs)

        total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup_steps = int(total_steps * float(self.optimizer_cfg["warmup_fraction"]))

        def schedule(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                return max(step / warmup_steps, 1e-3)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
