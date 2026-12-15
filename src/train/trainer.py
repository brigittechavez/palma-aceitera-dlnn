"""Bucle de entrenamiento modular con AMP, scheduler, early stopping y checkpointing.

Cubre los cuatro requisitos de la parte A.2 del enunciado:
scheduling del learning rate, entrenamiento en precisión mixta, parada temprana y
serialización del mejor checkpoint.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.train.metrics import compute_metrics
from src.utils.common import ensure_dir, get_logger

LOGGER = get_logger(__name__)


@dataclass
class EarlyStopping:
    """Detiene el entrenamiento cuando la métrica vigilada deja de mejorar.

    Args:
        monitor: nombre de la métrica.
        mode: ``"max"`` o ``"min"``.
        patience: épocas sin mejora que se toleran.
        min_delta: mejora mínima para considerarla real.
    """

    monitor: str = "val_f1_pos"
    mode: str = "max"
    patience: int = 6
    min_delta: float = 0.002
    best: float = field(init=False)
    counter: int = field(default=0, init=False)
    best_epoch: int = field(default=-1, init=False)

    def __post_init__(self) -> None:
        self.best = -np.inf if self.mode == "max" else np.inf

    def improved(self, value: float) -> bool:
        """Indica si el valor mejora al mejor histórico por encima de ``min_delta``."""
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Registra la métrica de la época. Devuelve True si hay que detenerse."""
        if self.improved(value):
            self.best, self.best_epoch, self.counter = value, epoch, 0
        else:
            self.counter += 1
        return self.counter >= self.patience


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Crea el optimizador, con learning rates diferenciados si el config los define."""
    from src.models.factory import split_parameters

    name = cfg["name"].lower()
    weight_decay = float(cfg.get("weight_decay", 0.0))
    if "lr_backbone" in cfg:
        backbone, head = split_parameters(model)
        groups = [
            {"params": backbone, "lr": float(cfg["lr_backbone"])},
            {"params": head, "lr": float(cfg["lr_head"])},
        ]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": float(cfg["lr"])}]

    if name == "adam":
        return torch.optim.Adam(groups, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(groups, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Optimizador no soportado: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict, epochs: int, steps_per_epoch: int):
    """Crea el scheduler. Devuelve ``(scheduler, por_paso)``.

    ``por_paso`` indica si hay que llamar a ``step()`` en cada batch (OneCycle) o al
    terminar la época (el resto).
    """
    name = cfg["name"].lower()
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, int(cfg["step_size"]), float(cfg["gamma"])), False
    if name == "cosine":
        warmup = int(cfg.get("warmup_epochs", 0))
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup, 1))
        if warmup:
            warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
            return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup]), False
        return cosine, False
    if name == "onecycle":
        max_lrs = [group["lr"] for group in optimizer.param_groups]
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lrs, epochs=epochs, steps_per_epoch=steps_per_epoch,
            pct_start=float(cfg.get("pct_start", 0.15)),
        ), True
    if name == "none":
        return None, False
    raise ValueError(f"Scheduler no soportado: {name}")


class Trainer:
    """Entrenador reutilizable para los dos experimentos (baseline y afinado).

    Args:
        model: red a entrenar.
        train_loader / val_loader: DataLoaders.
        cfg: sección ``train_common`` fusionada con la del experimento.
        device: dispositivo de cómputo.
        class_weights: pesos para la CrossEntropy (None si no se usan).
        run_name: nombre del experimento, usado en los archivos de salida.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: torch.device,
        class_weights: torch.Tensor | None = None,
        run_name: str = "run",
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.run_name = run_name

        self.epochs = int(cfg["max_epochs"])
        # AMP solo tiene sentido con CUDA; en CPU se desactiva solo.
        self.amp = bool(cfg.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)

        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device) if class_weights is not None else None,
            label_smoothing=float(cfg.get("loss", {}).get("label_smoothing", 0.0)),
        )
        self.optimizer = build_optimizer(model, cfg["optimizer"])
        self.scheduler, self.step_per_batch = build_scheduler(
            self.optimizer, cfg["scheduler"], self.epochs, len(train_loader)
        )
        es_cfg = cfg["early_stopping"]
        self.early = EarlyStopping(es_cfg["monitor"], es_cfg["mode"], int(es_cfg["patience"]), float(es_cfg["min_delta"]))
        self.ckpt_dir = ensure_dir(cfg["checkpoint_dir"])
        self.history: list[dict[str, Any]] = []

    def _run_epoch(self) -> dict[str, float]:
        """Una época de entrenamiento."""
        self.model.train()
        total_loss, seen, correct = 0.0, 0, 0
        start = time.perf_counter()
        for images, targets in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(self.device.type, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None and self.step_per_batch:
                self.scheduler.step()
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            seen += targets.size(0)
        return {
            "train_loss": total_loss / seen,
            "train_acc": correct / seen,
            "train_time_s": time.perf_counter() - start,
            "samples_per_sec": seen / (time.perf_counter() - start),
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, threshold: float = 0.5) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """Evalúa el modelo y devuelve (métricas, probabilidades, etiquetas)."""
        self.model.eval()
        probs_all, labels_all, total_loss, seen = [], [], 0.0, 0
        for images, targets in loader:
            images = images.to(self.device, non_blocking=True)
            targets_dev = targets.to(self.device, non_blocking=True)
            with torch.amp.autocast(self.device.type, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets_dev)
            total_loss += loss.item() * targets.size(0)
            seen += targets.size(0)
            probs_all.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
            labels_all.append(targets.numpy())
        probs = np.concatenate(probs_all)
        labels = np.concatenate(labels_all)
        metrics = compute_metrics(labels, probs, threshold)
        metrics["loss"] = total_loss / seen
        return metrics, probs, labels

    def fit(self) -> dict[str, Any]:
        """Entrena hasta ``max_epochs`` o hasta que salte la parada temprana."""
        best_path = self.ckpt_dir / f"{self.run_name}_best.pt"
        LOGGER.info("[%s] entrenando %d épocas | AMP=%s | %d batches/época",
                    self.run_name, self.epochs, self.amp, len(self.train_loader))
        start = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            train_stats = self._run_epoch()
            val_metrics, _, _ = self.evaluate(self.val_loader)
            if self.scheduler is not None and not self.step_per_batch:
                self.scheduler.step()

            record = {
                "epoch": epoch,
                **train_stats,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            self.history.append(record)
            LOGGER.info(
                "[%s] época %02d | loss %.4f | val_loss %.4f | val_acc %.4f | val_f1_pos %.4f | val_pr_auc %.4f | %.0f img/s",
                self.run_name, epoch, record["train_loss"], record["val_loss"], record["val_accuracy"],
                record["val_f1_pos"], record.get("val_pr_auc", float("nan")), record["samples_per_sec"],
            )

            monitored = record[self.early.monitor]
            if self.early.improved(monitored) or self.early.best_epoch < 0:
                torch.save(
                    {"model_state": self.model.state_dict(), "epoch": epoch,
                     "metrics": val_metrics, "config": self.cfg},
                    best_path,
                )
            if self.early.step(monitored, epoch):
                LOGGER.info("[%s] parada temprana en la época %d (mejor: %d, %s=%.4f)",
                            self.run_name, epoch, self.early.best_epoch, self.early.monitor, self.early.best)
                break

        summary = {
            "run_name": self.run_name,
            "epochs_run": len(self.history),
            "best_epoch": self.early.best_epoch,
            "best_value": float(self.early.best),
            "monitor": self.early.monitor,
            "total_time_s": round(time.perf_counter() - start, 1),
            "checkpoint": str(best_path),
            "checkpoint_mb": round(best_path.stat().st_size / 2**20, 2),
            "amp": self.amp,
        }
        history_path = self.ckpt_dir.parent / "logs" / f"{self.run_name}_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps({"summary": summary, "history": self.history}, indent=2), encoding="utf-8")
        LOGGER.info("[%s] terminado en %.0f s. Checkpoint: %s (%.2f MB)",
                    self.run_name, summary["total_time_s"], best_path.name, summary["checkpoint_mb"])
        return summary

    def load_best(self) -> None:
        """Carga en el modelo los pesos del mejor checkpoint."""
        path = self.ckpt_dir / f"{self.run_name}_best.pt"
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state"])
