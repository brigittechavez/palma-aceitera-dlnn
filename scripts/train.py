"""Fase 2: entrena un experimento (baseline o tuned) y evalúa en validación y test.

Uso:
    python -m scripts.train --experiment baseline
    python -m scripts.train --experiment tuned
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.models.factory import build_model, count_parameters
from src.train.metrics import best_threshold, compute_metrics, metrics_by_group
from src.train.trainer import Trainer
from src.utils.common import device_info, get_logger, load_config, resolve, save_json, set_seed

LOGGER = get_logger(__name__)


def score_bucket(scores: np.ndarray) -> np.ndarray:
    """Agrupa la confianza del anotador en tres tramos, para el análisis de errores."""
    return np.where(scores >= 1.0, "score=1.0", np.where(scores >= 0.6, "0.6<=score<1.0", "score<0.6"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena un experimento del proyecto")
    parser.add_argument("--experiment", default="tuned", help="baseline, tuned o una ablación (ver configs/config.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="Sobrescribe max_epochs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None, help="Submuestra el train (pruebas rápidas)")
    parser.add_argument("--eval-only", action="store_true",
                        help="No entrena: carga el mejor checkpoint y rehace la evaluación")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    exp_cfg = cfg["experiments"][args.experiment]
    run_cfg = {**cfg["train_common"], **exp_cfg}
    if args.epochs:
        run_cfg["max_epochs"] = args.epochs
    loader_cfg = dict(cfg["loader"])
    if args.batch_size:
        loader_cfg["batch_size"] = args.batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Hardware: %s", device_info())

    data_cfg = cfg["data"]
    train_ds = OilPalmDataset(
        data_cfg["manifest"], data_cfg["raw_root"], "train",
        build_transforms("train", data_cfg, exp_cfg["augment"], exp_cfg.get("augment_params")),
        data_cfg.get("min_score_train", 0.0),
    )
    val_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))

    if args.limit_train:
        train_ds.frame = train_ds.frame.sample(args.limit_train, random_state=cfg["seed"]).reset_index(drop=True)
        train_ds.paths = train_ds.frame.path.tolist()
        train_ds.labels = train_ds.frame.label.to_numpy()

    LOGGER.info("Datos: train=%d %s | val=%d | test=%d",
                len(train_ds), train_ds.class_counts, len(val_ds), len(test_ds))

    # Estrategia contra el desbalance: pesos en la loss, sampler balanceado o nada.
    imbalance = run_cfg.get("imbalance", "none")
    sampler, class_weights = None, None
    if imbalance == "class_weights":
        class_weights = train_ds.class_weights()
        LOGGER.info("Pesos de clase: %s", class_weights.tolist())
    elif imbalance == "sampler":
        sampler = train_ds.sampler()

    # Solo el loader de entrenamiento mantiene procesos vivos; los de evaluación usan menos
    # para no agotar la RAM del equipo (ver docs/avance.md, Fase 2).
    eval_workers = int(loader_cfg.get("eval_num_workers", 2))
    train_loader = build_dataloader(train_ds, loader_cfg, shuffle=True, sampler=sampler, drop_last=True)
    val_loader = build_dataloader(val_ds, loader_cfg, num_workers=eval_workers, persistent=False)
    test_loader = build_dataloader(test_ds, loader_cfg, num_workers=eval_workers, persistent=False)

    model = build_model(
        exp_cfg["arch"], num_classes=2, pretrained=exp_cfg["pretrained"],
        freeze_backbone=exp_cfg["freeze_backbone"], head=exp_cfg["head"],
    )
    params = count_parameters(model)
    LOGGER.info("Modelo %s | parámetros: %s", exp_cfg["arch"], params)

    trainer = Trainer(model, train_loader, val_loader, run_cfg, device, class_weights, run_name=args.experiment)
    if args.eval_only:
        # Reaprovecha un entrenamiento ya hecho: el resumen viene del historial en disco.
        history_path = resolve(f"artifacts/logs/{args.experiment}_history.json")
        summary = json.loads(history_path.read_text(encoding="utf-8"))["summary"]
        LOGGER.info("Modo --eval-only: resumen leído de %s", history_path.name)
    else:
        summary = trainer.fit()
    trainer.load_best()

    # El umbral se elige SOLO en validación y luego se aplica tal cual al test.
    val_metrics_05, val_probs, val_labels = trainer.evaluate(val_loader)
    threshold, val_f1 = best_threshold(val_labels, val_probs, "f1_pos")
    val_metrics = compute_metrics(val_labels, val_probs, threshold)
    LOGGER.info("Umbral elegido en validación: %.4f (F1 pos %.4f, frente a %.4f con 0.5)",
                threshold, val_f1, val_metrics_05["f1_pos"])

    test_metrics_05, test_probs, test_labels = trainer.evaluate(test_loader)
    test_metrics = compute_metrics(test_labels, test_probs, threshold)
    LOGGER.info("TEST con umbral %.3f -> acc %.4f | F1 pos %.4f | F1 macro %.4f | PR-AUC %.4f",
                threshold, test_metrics["accuracy"], test_metrics["f1_pos"],
                test_metrics["f1_macro"], test_metrics.get("pr_auc", float("nan")))

    by_score = metrics_by_group(test_labels, test_probs, score_bucket(test_ds.scores), threshold)
    by_year = metrics_by_group(test_labels, test_probs, test_ds.frame.year.to_numpy(), threshold)

    result = {
        "experiment": args.experiment,
        "config": exp_cfg,
        "run_config": {k: v for k, v in run_cfg.items() if k != "augment_params"},
        "hardware": device_info(),
        "parameters": params,
        "dataset_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds),
                          "train_class_counts": train_ds.class_counts},
        "training_summary": summary,
        "threshold": threshold,
        "val_metrics_at_0.5": val_metrics_05,
        "val_metrics_at_threshold": val_metrics,
        "test_metrics_at_0.5": test_metrics_05,
        "test_metrics_at_threshold": test_metrics,
        "test_by_annotator_score": by_score,
        "test_by_year": by_year,
    }
    save_json(result, f"artifacts/logs/{args.experiment}_results.json")

    predictions = pd.DataFrame({
        "path": test_ds.paths, "original_id": test_ds.frame.original_id,
        "label": test_labels, "prob": test_probs, "score": test_ds.scores,
        "year": test_ds.frame.year, "pred": (test_probs >= threshold).astype(int),
    })
    out_csv = resolve(f"artifacts/logs/{args.experiment}_test_predictions.csv")
    predictions.to_csv(out_csv, index=False)
    LOGGER.info("Resultados guardados. Predicciones de test en %s", out_csv)


if __name__ == "__main__":
    main()
