"""Figuras de la fase 2: curvas de aprendizaje, matrices de confusión y curvas PR/ROC."""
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

LOGGER = get_logger(__name__)
CLASS_NAMES = ["sin_palma", "con_palma"]


def load_history(experiment: str) -> tuple[pd.DataFrame, dict]:
    """Lee el historial de entrenamiento guardado por el Trainer."""
    payload = json.loads(resolve(f"artifacts/logs/{experiment}_history.json").read_text(encoding="utf-8"))
    return pd.DataFrame(payload["history"]), payload["summary"]


def plot_curves(experiments: list[str], out_dir) -> None:
    """Curvas de pérdida, F1 y learning rate por época."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    colors = {"baseline": "#4c78a8", "tuned": "#f58518"}
    for experiment in experiments:
        try:
            history, summary = load_history(experiment)
        except FileNotFoundError:
            LOGGER.warning("Sin historial para %s", experiment)
            continue
        color = colors.get(experiment, None)
        axes[0].plot(history.epoch, history.train_loss, label=f"{experiment} · train", color=color)
        axes[0].plot(history.epoch, history.val_loss, "--", label=f"{experiment} · val", color=color)
        axes[1].plot(history.epoch, history.val_f1_pos, label=f"{experiment} · F1 con_palma", color=color)
        axes[1].plot(history.epoch, history.val_accuracy, ":", label=f"{experiment} · accuracy", color=color)
        best = summary["best_epoch"]
        axes[1].axvline(best, color=color, alpha=0.35, linestyle="-.")
        axes[1].annotate(f"mejor ép. {best}", (best, history.val_f1_pos.max()), fontsize=8,
                         textcoords="offset points", xytext=(4, -12), color=color)
        axes[2].plot(history.epoch, history.lr, label=experiment, color=color)

    axes[0].set_title("Pérdida")
    axes[1].set_title("Métricas de validación")
    axes[2].set_title("Learning rate")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("época")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Curvas de entrenamiento: baseline frente a modelo afinado")
    fig.savefig(out_dir / "curvas_entrenamiento.png", dpi=150)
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

    fig, axes = plt.subplots(len(available), 3, figsize=(13.5, 4.3 * len(available)), constrained_layout=True)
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
        for i in range(2):
            for j in range(2):
                share = matrix[i, j] / matrix[i].sum()
                ax.text(j, i, f"{matrix[i, j]}\n({share:.1%})", ha="center", va="center",
                        color="white" if share > 0.5 else "black", fontsize=10)
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("predicción")
        ax.set_ylabel("real")
        ax.set_title(f"{experiment}: matriz de confusión (umbral {threshold:.3f})")

        # Curva precisión-recall calculada desde cero.
        order = np.argsort(-probs)
        tp_cum = np.cumsum(labels[order])
        precision = tp_cum / np.arange(1, len(labels) + 1)
        recall = tp_cum / labels.sum()
        ax = axes[row, 1]
        ax.plot(recall, precision, color="#4c78a8")
        ax.axhline(labels.mean(), color="gray", linestyle="--", label=f"azar ({labels.mean():.3f})")
        ax.scatter([metrics["recall_pos"]], [metrics["precision_pos"]], color="#f58518", zorder=5,
                   label=f"umbral elegido ({threshold:.3f})")
        ax.set_xlabel("recall (con_palma)")
        ax.set_ylabel("precisión")
        ax.set_title(f"Curva PR · PR-AUC = {metrics.get('pr_auc', float('nan')):.4f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        grid = np.linspace(0.02, 0.98, 97)
        sweep = [compute_metrics(labels, probs, t) for t in grid]
        ax = axes[row, 2]
        ax.plot(grid, [m["f1_pos"] for m in sweep], label="F1 con_palma")
        ax.plot(grid, [m["precision_pos"] for m in sweep], label="precisión")
        ax.plot(grid, [m["recall_pos"] for m in sweep], label="recall")
        ax.axvline(threshold, color="#f58518", linestyle="--", label="umbral elegido en val")
        ax.set_xlabel("umbral de decisión")
        ax.set_title("Efecto del umbral (test)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.savefig(out_dir / "confusion_y_umbral.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Figuras de entrenamiento")
    parser.add_argument("--experiments", nargs="+", default=["baseline", "tuned"])
    args = parser.parse_args()
    out_dir = ensure_dir("reports/figures")
    plot_curves(args.experiments, out_dir)
    plot_confusion_and_curves(args.experiments, out_dir)
    LOGGER.info("Figuras de entrenamiento guardadas en %s", out_dir)


if __name__ == "__main__":
    main()
