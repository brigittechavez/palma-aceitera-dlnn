"""Training figures: learning curves, confusion matrices, precision-recall and threshold sweep.

Usage:
    python -m scripts.make_figures_training --experiments baseline tuned
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.train.metrics import compute_metrics
from src.utils.common import ensure_dir, get_logger, load_config, read_json, resolve
from src.utils.plotting import AMBER, BLUE, CLASS_LABELS, EXPERIMENT_COLORS, GREY, apply_report_style

LOGGER = get_logger(__name__)
POSITIVE = CLASS_LABELS[1]


def load_history(experiment: str) -> tuple[pd.DataFrame, dict] | None:
    """Read the training history written by the Trainer.

    Returns:
        ``(per-epoch history, run summary)``, or ``None`` if the run has no history.
    """
    payload = read_json(f"6_results/logs/{experiment}_history.json")
    if payload is None:
        return None
    return pd.DataFrame(payload["history"]), payload["summary"]


def plot_curves(experiments: list[str], out_dir: Path) -> None:
    """Loss, validation metrics and learning rate per epoch."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    for experiment in experiments:
        loaded = load_history(experiment)
        if loaded is None:
            LOGGER.warning("No training history for %s", experiment)
            continue
        history, summary = loaded
        color = EXPERIMENT_COLORS.get(experiment)
        axes[0].plot(history.epoch, history.train_loss, label=f"{experiment} · train", color=color)
        axes[0].plot(history.epoch, history.val_loss, "--", label=f"{experiment} · val", color=color)
        axes[1].plot(history.epoch, history.val_f1_pos, label=f"{experiment} · $F_1$ {POSITIVE}", color=color)
        axes[1].plot(history.epoch, history.val_accuracy, ":", label=f"{experiment} · accuracy", color=color)
        best = summary["best_epoch"]
        axes[1].axvline(best, color=color, alpha=0.35, linestyle="-.")
        axes[1].annotate(f"best epoch {best}", (best, history.val_f1_pos.max()), fontsize=8,
                         textcoords="offset points", xytext=(4, -12), color=color)
        axes[2].plot(history.epoch, history.lr, label=experiment, color=color)

    axes[0].set_title("Loss")
    axes[1].set_title("Validation metrics")
    axes[2].set_title("Learning rate")
    axes[0].set_ylabel("cross-entropy")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    fig.suptitle(f"Training curves: {' versus '.join(experiments)}", fontsize=10)
    fig.savefig(out_dir / "training_curves.png")
    plt.close(fig)


def plot_confusion_and_curves(experiments: list[str], out_dir: Path) -> None:
    """Confusion matrix, precision-recall curve and decision-threshold sweep on the test set."""
    available = []
    for experiment in experiments:
        path = resolve(f"6_results/logs/{experiment}_test_predictions.csv")
        results = read_json(f"6_results/logs/{experiment}_results.json")
        if path.exists() and results is not None:
            available.append((experiment, pd.read_csv(path), float(results["threshold"])))
    if not available:
        LOGGER.warning("No test predictions available; confusion figure skipped")
        return

    fig, axes = plt.subplots(len(available), 3, figsize=(13, 4.1 * len(available)), constrained_layout=True,
                             squeeze=False)
    class_names = [CLASS_LABELS[0], CLASS_LABELS[1]]

    for row, (experiment, predictions, threshold) in enumerate(available):
        labels = predictions.label.to_numpy()
        probs = predictions.prob.to_numpy()
        metrics = compute_metrics(labels, probs, threshold)

        matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        ax = axes[row, 0]
        ax.imshow(matrix, cmap="Blues")
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                share = matrix[i, j] / matrix[i].sum()
                ax.text(j, i, f"{matrix[i, j]}\n({share:.1%})", ha="center", va="center",
                        color="white" if share > 0.5 else "black", fontsize=10)
        ax.set_xticks([0, 1], class_names)
        ax.set_yticks([0, 1], class_names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"{experiment}: confusion matrix (threshold {threshold:.3f})")

        # Precision-recall curve computed from first principles.
        order = np.argsort(-probs)
        tp_cum = np.cumsum(labels[order])
        precision = tp_cum / np.arange(1, len(labels) + 1)
        recall = tp_cum / labels.sum()
        ax = axes[row, 1]
        ax.plot(recall, precision, color=BLUE)
        ax.axhline(labels.mean(), color=GREY, linestyle="--",
                   label=f"random classifier ({labels.mean():.3f})")
        ax.scatter([metrics["recall_pos"]], [metrics["precision_pos"]], color=AMBER, zorder=5,
                   label=f"chosen threshold ({threshold:.3f})")
        ax.set_xlabel(f"recall ({POSITIVE})")
        ax.set_ylabel("precision")
        ax.set_title(f"Precision-recall curve · PR-AUC = {metrics.get('pr_auc', float('nan')):.4f}")
        ax.legend(fontsize=8, loc="lower left")

        grid = np.linspace(0.02, 0.98, 97)
        sweep = [compute_metrics(labels, probs, t) for t in grid]
        ax = axes[row, 2]
        ax.plot(grid, [m["f1_pos"] for m in sweep], label=f"$F_1$ {POSITIVE}", color=BLUE)
        ax.plot(grid, [m["precision_pos"] for m in sweep], label="precision", color=AMBER)
        ax.plot(grid, [m["recall_pos"] for m in sweep], label="recall", color=GREY)
        ax.axvline(threshold, color=AMBER, linestyle="--", linewidth=1.1,
                   label="threshold chosen on validation")
        ax.set_xlabel("decision threshold")
        ax.set_title("Effect of the decision threshold (test set)")
        ax.legend(fontsize=8, loc="lower center")

    fig.savefig(out_dir / "confusion_and_threshold.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Training and evaluation figures")
    parser.add_argument("--experiments", nargs="+", default=["baseline", "tuned"])
    args = parser.parse_args()
    apply_report_style()
    out_dir = ensure_dir(load_config()["paths"]["figures"])
    plot_curves(args.experiments, out_dir)
    plot_confusion_and_curves(args.experiments, out_dir)
    LOGGER.info("Training figures written to %s", out_dir)


if __name__ == "__main__":
    main()
