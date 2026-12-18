"""Train one experiment and evaluate it on the validation and test splits.

The run is resumable: if ``5_models/checkpoints/<experiment>_last.pt`` exists, training
continues from the last completed epoch, and a finished run is not retrained (only
re-evaluated). Use ``--restart`` to discard previous checkpoints.

Usage:
    python -m scripts.train --experiment baseline
    python -m scripts.train --experiment tuned
    python -m scripts.train --experiment tuned --restart
    python -m scripts.train --experiment tuned --seed 7     # replicate -> run name tuned_seed7
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.models.factory import build_model, count_parameters
from src.train.metrics import best_threshold, compute_metrics, metrics_by_group
from src.train.trainer import Trainer
from src.utils.common import device_info, get_logger, load_config, resolve, save_json, set_seed


def score_bucket(scores: np.ndarray) -> np.ndarray:
    """Group the annotator agreement score into three bands for the error analysis."""
    return np.where(scores >= 1.0, "score=1.0", np.where(scores >= 0.6, "0.6<=score<1.0", "score<0.6"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate one experiment")
    parser.add_argument("--experiment", default="tuned",
                        help="baseline, tuned or an ablation (see 2_code/configs/config.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="override max_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="override loader.batch_size")
    parser.add_argument("--limit-train", type=int, default=None, help="subsample train (smoke tests)")
    parser.add_argument("--seed", type=int, default=None,
                        help="replicate with another seed; outputs are named <experiment>_seed<N>")
    parser.add_argument("--restart", action="store_true",
                        help="ignore and overwrite existing checkpoints of this experiment")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    seed = cfg["seed"] if args.seed is None else args.seed
    # The default seed keeps the plain experiment name; replicates get a suffix. The data
    # split is read from the manifest, so every replicate sees exactly the same partition
    # and only weight initialisation, augmentation and batch order change.
    run_name = args.experiment if seed == cfg["seed"] else f"{args.experiment}_seed{seed}"
    logger = get_logger(__name__, log_file=f"6_results/logs/{run_name}_run.log")
    set_seed(seed)
    if args.experiment not in cfg["experiments"]:
        raise SystemExit(f"Unknown experiment '{args.experiment}'. Options: {list(cfg['experiments'])}")
    exp_cfg = cfg["experiments"][args.experiment]
    run_cfg = {**cfg["train_common"], **exp_cfg}
    if args.epochs:
        run_cfg["max_epochs"] = args.epochs
    loader_cfg = dict(cfg["loader"])
    if args.batch_size:
        loader_cfg["batch_size"] = args.batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Run: %s (seed %d) -- %s", run_name, seed, exp_cfg.get("description", ""))
    logger.info("Hardware: %s", device_info())

    # ------------------------------------------------------------------ data
    data_cfg = cfg["data"]
    train_ds = OilPalmDataset(
        data_cfg["manifest"], data_cfg["raw_root"], "train",
        build_transforms("train", data_cfg, exp_cfg["augment"], exp_cfg.get("augment_params")),
        data_cfg.get("min_score_train", 0.0),
    )
    val_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))

    if args.limit_train:
        train_ds.frame = train_ds.frame.sample(args.limit_train, random_state=seed).reset_index(drop=True)
        train_ds.paths = train_ds.frame.path.tolist()
        train_ds.labels = train_ds.frame.label.to_numpy()

    logger.info("Data: train=%d %s | val=%d | test=%d", len(train_ds), train_ds.class_counts, len(val_ds), len(test_ds))

    # Imbalance strategy: weighted loss, balanced sampler or none.
    imbalance = run_cfg.get("imbalance", "none")
    sampler, class_weights = None, None
    if imbalance == "class_weights":
        class_weights = train_ds.class_weights()
        logger.info("Class weights: %s", [round(w, 4) for w in class_weights.tolist()])
    elif imbalance == "sampler":
        sampler = train_ds.sampler()

    # Only the training loader keeps persistent workers; evaluation loaders use fewer,
    # short-lived workers to bound host memory.
    eval_workers = int(loader_cfg.get("eval_num_workers", 2))
    train_loader = build_dataloader(train_ds, loader_cfg, shuffle=True, sampler=sampler, drop_last=True)
    val_loader = build_dataloader(val_ds, loader_cfg, num_workers=eval_workers, persistent=False)
    test_loader = build_dataloader(test_ds, loader_cfg, num_workers=eval_workers, persistent=False)

    # ----------------------------------------------------------------- model
    model = build_model(
        exp_cfg["arch"], num_classes=2, pretrained=exp_cfg["pretrained"],
        freeze_backbone=exp_cfg["freeze_backbone"], head=exp_cfg["head"],
    )
    params = count_parameters(model)
    logger.info("Model %s | parameters: %s", exp_cfg["arch"], params)

    trainer = Trainer(model, train_loader, val_loader, run_cfg, device, class_weights, run_name=run_name)
    summary = trainer.fit(resume=not args.restart)
    trainer.load_best()

    # ------------------------------------------------------------ evaluation
    # The decision threshold is chosen on VALIDATION only and then applied unchanged to test.
    val_metrics_05, val_probs, val_labels = trainer.evaluate(val_loader)
    threshold, val_f1 = best_threshold(val_labels, val_probs, "f1_pos")
    val_metrics = compute_metrics(val_labels, val_probs, threshold)
    logger.info("Threshold selected on validation: %.4f (F1 pos %.4f vs %.4f at 0.5)",
                threshold, val_f1, val_metrics_05["f1_pos"])

    test_metrics_05, test_probs, test_labels = trainer.evaluate(test_loader)
    test_metrics = compute_metrics(test_labels, test_probs, threshold)
    logger.info("TEST at threshold %.3f -> acc %.4f | F1 pos %.4f | F1 macro %.4f | PR-AUC %.4f",
                threshold, test_metrics["accuracy"], test_metrics["f1_pos"],
                test_metrics["f1_macro"], test_metrics.get("pr_auc", float("nan")))

    by_score = metrics_by_group(test_labels, test_probs, score_bucket(test_ds.scores), threshold)
    by_year = metrics_by_group(test_labels, test_probs, test_ds.frame.year.to_numpy(), threshold)

    result = {
        "experiment": args.experiment,
        "run_name": run_name,
        "seed": seed,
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
    save_json(result, f"6_results/logs/{run_name}_results.json")

    predictions = pd.DataFrame({
        "path": test_ds.paths, "original_id": test_ds.frame.original_id,
        "label": test_labels, "prob": test_probs, "score": test_ds.scores,
        "year": test_ds.frame.year, "pred": (test_probs >= threshold).astype(int),
    })
    out_csv = resolve(f"6_results/logs/{run_name}_test_predictions.csv")
    predictions.to_csv(out_csv, index=False)
    # Validation probabilities are kept as well: post-hoc calibration (temperature
    # scaling) must be fitted on validation, never on test.
    pd.DataFrame({"path": val_ds.paths, "label": val_labels, "prob": val_probs}).to_csv(
        resolve(f"6_results/logs/{run_name}_val_predictions.csv"), index=False)
    logger.info("Results saved; test predictions written to %s", out_csv.name)


if __name__ == "__main__":
    main()
