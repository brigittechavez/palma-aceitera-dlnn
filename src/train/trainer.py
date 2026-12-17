"""Modular training loop with AMP, LR scheduling, early stopping and resumable checkpoints.

It covers the four requirements of Part A.2 of the assignment (learning-rate
scheduling, mixed-precision training, early stopping and best-checkpoint
serialisation) and adds fault tolerance: the full training state is written at the
end of every epoch, so an interrupted run (e.g. a Colab runtime that disconnects)
resumes from the last completed epoch instead of starting over, and a run that has
already finished is never retrained.

Files written per run (``<run>`` is the experiment name):

* ``checkpoints/<run>_best.pt``  -- weights of the epoch with the best monitored metric.
* ``checkpoints/<run>_last.pt``  -- full state: model, optimiser, scheduler, AMP scaler,
  early-stopping counters, history and RNG states.
* ``logs/<run>_history.json``    -- per-epoch metrics and the run summary.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.train.metrics import compute_metrics
from src.utils.common import ensure_dir, get_logger, resolve

LOGGER = get_logger(__name__)


@dataclass
class EarlyStopping:
    """Stop training when the monitored metric stops improving.

    Args:
        monitor: name of the monitored metric (a key of the epoch record).
        mode: ``"max"`` or ``"min"``.
        patience: number of epochs without improvement that are tolerated.
        min_delta: minimum change that counts as an improvement.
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
        """Return True if ``value`` beats the best value by more than ``min_delta``."""
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Record the epoch metric. Return True when training should stop."""
        if self.improved(value):
            self.best, self.best_epoch, self.counter = value, epoch, 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def state_dict(self) -> dict[str, Any]:
        """Serialisable state, stored in the resumable checkpoint."""
        return asdict(self)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the counters saved by :meth:`state_dict`."""
        self.best, self.counter, self.best_epoch = state["best"], state["counter"], state["best_epoch"]


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Create the optimiser, with discriminative learning rates when the config defines them.

    ``lr_backbone`` / ``lr_head`` give the pretrained backbone a smaller step than the
    freshly initialised head, which protects the ImageNet features during fine-tuning.
    """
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
    raise ValueError(f"Unsupported optimiser: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict, epochs: int, steps_per_epoch: int):
    """Create the LR scheduler. Return ``(scheduler, step_per_batch)``.

    ``step_per_batch`` tells whether ``step()`` is called after every batch (OneCycle)
    or once per epoch (all other schedules).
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
    raise ValueError(f"Unsupported scheduler: {name}")


def _rng_state() -> dict[str, Any]:
    """Capture every random generator, so a resumed run continues the same random stream."""
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


class Trainer:
    """Reusable trainer shared by every experiment (baseline, tuned and ablations).

    Args:
        model: network to train.
        train_loader: training DataLoader.
        val_loader: validation DataLoader (model selection and early stopping).
        cfg: the ``train_common`` section merged with the experiment section.
        device: compute device.
        class_weights: weights for the cross-entropy loss (``None`` = unweighted).
        run_name: experiment name, used for every output file.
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
        # Mixed precision is only meaningful on CUDA; it is disabled automatically on CPU.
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
        self.best_path = self.ckpt_dir / f"{run_name}_best.pt"
        self.last_path = self.ckpt_dir / f"{run_name}_last.pt"
        self.history_path = resolve(f"artifacts/logs/{run_name}_history.json")
        self.history: list[dict[str, Any]] = []
        self.elapsed_s = 0.0

    # ------------------------------------------------------------------ epochs
    def _run_epoch(self) -> dict[str, float]:
        """Run one training epoch and return its loss, accuracy and throughput."""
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
            # GradScaler multiplies the loss before backward so that small FP16 gradients
            # do not underflow, and unscales them before the optimiser step.
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None and self.step_per_batch:
                self.scheduler.step()
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            seen += targets.size(0)
        duration = time.perf_counter() - start
        return {
            "train_loss": total_loss / seen,
            "train_acc": correct / seen,
            "train_time_s": duration,
            "samples_per_sec": seen / duration,
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, threshold: float = 0.5) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """Evaluate the model. Return ``(metrics, positive-class probabilities, labels)``."""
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

    # ------------------------------------------------------------- checkpoints
    def _save_last(self, epoch: int, stopped_early: bool) -> None:
        """Write the resumable state. Written to a temp file first, so a crash mid-write
        never leaves a corrupt checkpoint behind."""
        state = {
            "epoch": epoch,
            "stopped_early": stopped_early,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state": self.scaler.state_dict(),
            "early_stopping": self.early.state_dict(),
            "history": self.history,
            "elapsed_s": self.elapsed_s,
            "rng_state": _rng_state(),
            "config": self.cfg,
        }
        tmp = self.last_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(self.last_path)

    def _restore_last(self) -> tuple[int, bool]:
        """Load ``<run>_last.pt``. Return ``(last completed epoch, early stopping triggered)``."""
        state = torch.load(self.last_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])
        if self.scheduler is not None and state["scheduler_state"] is not None:
            self.scheduler.load_state_dict(state["scheduler_state"])
        self.scaler.load_state_dict(state["scaler_state"])
        self.early.load_state_dict(state["early_stopping"])
        self.history = state["history"]
        self.elapsed_s = float(state.get("elapsed_s", 0.0))
        _set_rng_state(state["rng_state"])
        return int(state["epoch"]), bool(state.get("stopped_early", False))

    def _summary(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "epochs_run": len(self.history),
            "best_epoch": self.early.best_epoch,
            "best_value": float(self.early.best),
            "monitor": self.early.monitor,
            "total_time_s": round(self.elapsed_s, 1),
            "checkpoint": self.best_path.name,
            "checkpoint_mb": round(self.best_path.stat().st_size / 2**20, 2),
            "amp": self.amp,
        }

    def _write_history(self, summary: dict[str, Any]) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(json.dumps({"summary": summary, "history": self.history}, indent=2),
                                     encoding="utf-8")

    # --------------------------------------------------------------------- fit
    def fit(self, resume: bool = True) -> dict[str, Any]:
        """Train until ``max_epochs`` or until early stopping triggers.

        Args:
            resume: if True and ``<run>_last.pt`` exists, continue from the last completed
                epoch; a run already marked as completed is returned without retraining.
        """
        start_epoch = 1
        if resume and self.last_path.exists():
            last_epoch, stopped_early = self._restore_last()
            # A run is finished if early stopping fired or the epoch budget is exhausted;
            # raising max_epochs therefore extends a run that ended on its budget.
            if stopped_early or last_epoch >= self.epochs:
                LOGGER.info("[%s] already trained (%d epochs, best epoch %d); training skipped.",
                            self.run_name, last_epoch, self.early.best_epoch)
                summary = self._summary()
                self._write_history(summary)
                return summary
            start_epoch = last_epoch + 1
            LOGGER.info("[%s] resuming from epoch %d (best so far: epoch %d, %s=%.4f).",
                        self.run_name, start_epoch, self.early.best_epoch, self.early.monitor, self.early.best)

        LOGGER.info("[%s] training up to %d epochs | AMP=%s | %d batches/epoch",
                    self.run_name, self.epochs, self.amp, len(self.train_loader))

        epoch = start_epoch - 1
        for epoch in range(start_epoch, self.epochs + 1):
            epoch_start = time.perf_counter()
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
                "[%s] epoch %02d | loss %.4f | val_loss %.4f | val_acc %.4f | val_f1_pos %.4f | val_pr_auc %.4f | %.0f img/s",
                self.run_name, epoch, record["train_loss"], record["val_loss"], record["val_accuracy"],
                record["val_f1_pos"], record.get("val_pr_auc", float("nan")), record["samples_per_sec"],
            )

            monitored = record[self.early.monitor]
            if self.early.improved(monitored) or self.early.best_epoch < 0:
                torch.save({"model_state": self.model.state_dict(), "epoch": epoch,
                            "metrics": val_metrics, "config": self.cfg}, self.best_path)
            stop = self.early.step(monitored, epoch)
            self.elapsed_s += time.perf_counter() - epoch_start
            self._save_last(epoch, stopped_early=stop)
            if stop:
                LOGGER.info("[%s] early stopping at epoch %d (best: %d, %s=%.4f)",
                            self.run_name, epoch, self.early.best_epoch, self.early.monitor, self.early.best)
                break

        summary = self._summary()
        self._write_history(summary)
        LOGGER.info("[%s] finished in %.0f s. Best checkpoint: %s (%.2f MB)",
                    self.run_name, summary["total_time_s"], self.best_path.name, summary["checkpoint_mb"])
        return summary

    def load_best(self) -> None:
        """Load the weights of the best checkpoint into the model."""
        state = torch.load(self.best_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state"])
