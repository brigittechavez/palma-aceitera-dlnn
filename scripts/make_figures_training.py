"""Figuras de la fase 2: curvas de aprendizaje, matrices de confusión y curvas PR/ROC.

Los rótulos van en inglés porque estas figuras se insertan en el informe en inglés
(ver ``src/utils/plotting.py``).
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.train.metrics import compute_metrics
from src.utils.common import ensure_dir, get_logger, resolve
from src.utils.plotting import AMBAR, AZUL, COLOR_EXPERIMENTO, GRIS, apply_report_style

LOGGER = get_logger(__name__)
CLASS_NAMES = ["no_palm", "palm"]
NOMBRE_EXPERIMENTO = {"baseline": "baseline", "tuned": "tuned"}


def load_history(experiment: str) -> tuple[pd.DataFrame, dict]:
    """Lee el historial de entrenamiento guardado por el Trainer."""
    payload = json.loads(resolve(f"artifacts/logs/{experiment}_history.json").read_text(encoding="utf-8"))
    return pd.DataFrame(payload["history"]), payload["summary"]


def plot_curves(experiments: list[str], out_dir) -> None:
    """Curvas de pérdida, F1 y learning rate por época."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    colors = COLOR_EXPERIMENTO
    for experiment in experiments:
        try:
            history, summary = load_history(experiment)
        except FileNotFoundError:
            LOGGER.warning("Sin historial para %s", experiment)
            continue
        color = colors.get(experiment, None)
        axes[0].plot(history.epoch, history.train_loss, label=f"{experiment} · train", color=color)
        axes[0].plot(history.epoch, history.val_loss, "--", label=f"{experiment} · val", color=color)
        axes[1].plot(history.epoch, history.val_f1_pos, label=f"{experiment} · $F_1$ palm", color=color)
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
    fig.suptitle("Training curves: baseline versus tuned model", fontsize=10)
    fig.savefig(out_dir / "curvas_entrenamiento.png")
    plt.close(fig)


def plot_confusion_and_curves(experiments: list[str], out_dir) -> None:
    """Matriz de confusión, curva precisión-recall y barrido de umbral."""
    available = []
    for experiment in experiments:
        path = resolve(f"artifacts/logs/{experiment}_test_predictions.csv")
        if path.exists():
            available.append((experiment, pd.read_csv(path)))
    if not available:
        return

    fig, axes = plt.subplots(len(available), 3, figsize=(13, 4.1 * len(available)), constrained_layout=True)
    if len(available) == 1:
        axes = axes.reshape(1, -1)

    for row, (experiment, predictions) in enumerate(available):
        results = json.loads(resolve(f"artifacts/logs/{experiment}_results.json").read_text(encoding="utf-8"))
        threshold = results["threshold"]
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
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"{experiment}: confusion matrix (threshold {threshold:.3f})")

        # Curva precisión-recall calculada desde cero.
        order = np.argsort(-probs)
        tp_cum = np.cumsum(labels[order])
        precision = tp_cum / np.arange(1, len(labels) + 1)
        recall = tp_cum / labels.sum()
        ax = axes[row, 1]
        ax.plot(recall, precision, color=AZUL)
        ax.axhline(labels.mean(), color=GRIS, linestyle="--",
                   label=f"random classifier ({labels.mean():.3f})")
        ax.scatter([metrics["recall_pos"]], [metrics["precision_pos"]], color=AMBAR, zorder=5,
                   label=f"chosen threshold ({threshold:.3f})")
        ax.set_xlabel("recall (palm)")
        ax.set_ylabel("precision")
        ax.set_title(f"Precision-recall curve · PR-AUC = {metrics.get('pr_auc', float('nan')):.4f}")
        ax.legend(fontsize=8, loc="lower left")

        grid = np.linspace(0.02, 0.98, 97)
        sweep = [compute_metrics(labels, probs, t) for t in grid]
        ax = axes[row, 2]
        ax.plot(grid, [m["f1_pos"] for m in sweep], label="$F_1$ palm", color=AZUL)
        ax.plot(grid, [m["precision_pos"] for m in sweep], label="precision", color=AMBAR)
        ax.plot(grid, [m["recall_pos"] for m in sweep], label="recall", color=GRIS)
        ax.axvline(threshold, color=AMBAR, linestyle="--", linewidth=1.1,
                   label="threshold chosen on validation")
        ax.set_xlabel("decision threshold")
        ax.set_title("Effect of the decision threshold (test set)")
        ax.legend(fontsize=8, loc="lower center")

    fig.savefig(out_dir / "confusion_y_umbral.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Figuras de entrenamiento")
    parser.add_argument("--experiments", nargs="+", default=["baseline", "tuned"])
    args = parser.parse_args()
    apply_report_style()
    out_dir = ensure_dir("reports/figures")
    plot_curves(args.experiments, out_dir)
    plot_confusion_and_curves(args.experiments, out_dir)
    LOGGER.info("Figuras de entrenamiento guardadas en %s", out_dir)


if __name__ == "__main__":
    main()
