"""Statistical analysis of the trained models: variability, significance and calibration.

Answers three questions the point estimates of the training script cannot:

1. **How stable is each recipe?** Every experiment is replicated with several seeds
   (``python -m scripts.train --experiment <exp> --seed <s>``); this script reports
   mean +/- standard deviation over the replicates.
2. **Are the differences real?** For each comparison of interest (tuned vs baseline and
   every ablation vs its reference), on the same test images: a paired bootstrap CI of
   the difference in F1 and PR-AUC, and an exact McNemar test on the predictions.
3. **Can the probabilities be trusted?** Expected calibration error, Brier score and
   reliability diagrams, before and after temperature scaling fitted on validation.

Outputs: ``6_results/logs/statistical_analysis.json`` and two figures in ``6_results/figures``.

Usage:
    python -m scripts.statistical_analysis
"""
from __future__ import annotations

import argparse
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.statistics import (
    apply_temperature, bootstrap_ci, brier_score, expected_calibration_error, fit_temperature,
    mcnemar_test, paired_bootstrap_diff, reliability_bins,
)
from src.train.metrics import average_precision, compute_metrics, roc_auc
from src.utils.common import ensure_dir, get_logger, load_config, read_json, resolve, save_json
from src.utils.plotting import apply_report_style

LOGGER = get_logger(__name__, log_file="6_results/logs/statistical_analysis_run.log")

#: (reference, candidate, factor isolated by the comparison)
COMPARISONS = [
    ("baseline", "tuned", "full recipe (eight factors at once)"),
    ("baseline", "abl_architecture", "architecture only (ResNet-18 -> EfficientNet-B0, frozen)"),
    ("abl_no_class_weights", "tuned", "class weights"),
    ("abl_minimal_aug", "tuned", "custom augmentations"),
]


def f1_at(threshold: float, labels: np.ndarray, probs: np.ndarray) -> float:
    """F1 of the positive class at a fixed threshold (bootstrap-compatible signature)."""
    return compute_metrics(labels, probs, threshold)["f1_pos"]


def load_predictions(run: str, split: str = "test") -> pd.DataFrame | None:
    path = resolve(f"6_results/logs/{run}_{split}_predictions.csv")
    return pd.read_csv(path).sort_values("path").reset_index(drop=True) if path.exists() else None


def replicate_table(cfg: dict, seeds: list[int]) -> dict:
    """Mean and standard deviation over seed replicates of every experiment."""
    table = {}
    for exp in cfg["experiments"]:
        runs = [exp if s == cfg["seed"] else f"{exp}_seed{s}" for s in seeds]
        rows = []
        for run in runs:
            res = read_json(f"6_results/logs/{run}_results.json")
            if res:
                t = res["test_metrics_at_threshold"]
                rows.append({"run": run, "f1_pos": t["f1_pos"], "pr_auc": t["pr_auc"], "roc_auc": t["roc_auc"],
                             "accuracy": t["accuracy"], "best_epoch": res["training_summary"]["best_epoch"]})
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        table[exp] = {
            "n_seeds": len(frame), "runs": frame.run.tolist(),
            **{f"{m}_mean": float(frame[m].mean()) for m in ("f1_pos", "pr_auc", "roc_auc", "accuracy")},
            **{f"{m}_std": float(frame[m].std(ddof=1)) if len(frame) > 1 else 0.0
               for m in ("f1_pos", "pr_auc", "roc_auc", "accuracy")},
            "per_run": rows,
        }
        LOGGER.info("%-22s seeds=%d | F1 %.4f +/- %.4f | PR-AUC %.4f +/- %.4f", exp, len(frame),
                    table[exp]["f1_pos_mean"], table[exp]["f1_pos_std"],
                    table[exp]["pr_auc_mean"], table[exp]["pr_auc_std"])
    return table


def confidence_intervals(cfg: dict, n_boot: int) -> dict:
    """Bootstrap 95 % CIs of the main run (default seed) of every experiment."""
    out = {}
    for exp in cfg["experiments"]:
        pred, res = load_predictions(exp), read_json(f"6_results/logs/{exp}_results.json")
        if pred is None or res is None:
            continue
        y, p, thr = pred.label.to_numpy(), pred.prob.to_numpy(), res["threshold"]
        out[exp] = {
            "f1_pos": bootstrap_ci(y, p, partial(f1_at, thr), n_boot, seed=cfg["seed"]),
            "pr_auc": bootstrap_ci(y, p, average_precision, n_boot, seed=cfg["seed"]),
            "roc_auc": bootstrap_ci(y, p, roc_auc, n_boot, seed=cfg["seed"]),
        }
    return out


def paired_comparisons(cfg: dict, n_boot: int) -> list[dict]:
    """Paired bootstrap and McNemar test for every comparison in :data:`COMPARISONS`."""
    out = []
    for ref, cand, factor in COMPARISONS:
        pa, pb = load_predictions(ref), load_predictions(cand)
        ra, rb = read_json(f"6_results/logs/{ref}_results.json"), read_json(f"6_results/logs/{cand}_results.json")
        if pa is None or pb is None:
            continue
        assert (pa.path == pb.path).all(), "test sets differ between runs"
        y = pa.label.to_numpy()
        # Each model is evaluated at its own validation-selected threshold.
        f1_diff = _paired_f1(y, pa.prob.to_numpy(), pb.prob.to_numpy(), ra["threshold"], rb["threshold"],
                             n_boot, cfg["seed"])
        pr_diff = paired_bootstrap_diff(y, pa.prob.to_numpy(), pb.prob.to_numpy(), average_precision,
                                        n_boot, seed=cfg["seed"])
        mcn = mcnemar_test(y, pa.pred.to_numpy(), pb.pred.to_numpy())
        out.append({"reference": ref, "candidate": cand, "factor": factor,
                    "f1_pos_diff": f1_diff, "pr_auc_diff": pr_diff, "mcnemar": mcn})
        LOGGER.info("%s vs %s | dF1 %+.4f [%+.4f, %+.4f] | dPR-AUC %+.4f | McNemar p=%.4g (%d vs %d)",
                    cand, ref, f1_diff["diff"], f1_diff["low"], f1_diff["high"], pr_diff["diff"],
                    mcn["p_value"], mcn["a_wrong_b_right"], mcn["a_right_b_wrong"])
    return out


def _paired_f1(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, ta: float, tb: float,
               n_boot: int, seed: int) -> dict:
    """Paired bootstrap of F1(B at its threshold) - F1(A at its threshold)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs[b] = f1_at(tb, y[idx], pb[idx]) - f1_at(ta, y[idx], pa[idx])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": f1_at(tb, y, pb) - f1_at(ta, y, pa), "low": float(low), "high": float(high),
            "p_b_not_better": float(np.mean(diffs <= 0))}


def calibration(cfg: dict, experiments: list[str]) -> dict:
    """ECE / Brier before and after temperature scaling (fitted on validation)."""
    out = {}
    for exp in experiments:
        val, test = load_predictions(exp, "val"), load_predictions(exp)
        if val is None or test is None:
            continue
        t = fit_temperature(val.label.to_numpy(), val.prob.to_numpy())
        y, p = test.label.to_numpy(), test.prob.to_numpy()
        p_cal = apply_temperature(p, t)
        out[exp] = {
            "temperature": t,
            "ece_before": expected_calibration_error(y, p), "ece_after": expected_calibration_error(y, p_cal),
            "brier_before": brier_score(y, p), "brier_after": brier_score(y, p_cal),
            "bins_before": reliability_bins(y, p), "bins_after": reliability_bins(y, p_cal),
        }
        LOGGER.info("%-10s T=%.3f | ECE %.4f -> %.4f | Brier %.4f -> %.4f", exp, t,
                    out[exp]["ece_before"], out[exp]["ece_after"], out[exp]["brier_before"], out[exp]["brier_after"])
    return out


def plot_reliability(calib: dict, out_path) -> None:
    apply_report_style()
    fig, axes = plt.subplots(1, len(calib), figsize=(5.2 * len(calib), 4.6), squeeze=False)
    for ax, (exp, c) in zip(axes[0], calib.items()):
        ax.plot([0.5, 1], [0.5, 1], color="grey", ls="--", lw=1, label="perfect calibration")
        for key, label, marker in (("bins_before", f"raw (ECE {c['ece_before']:.3f})", "o"),
                                   ("bins_after", f"T={c['temperature']:.2f} (ECE {c['ece_after']:.3f})", "s")):
            bins = c[key]
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker=marker, label=label)
        ax.set_xlabel("confidence of the predicted class")
        ax.set_ylabel("observed accuracy")
        ax.set_title(f"Reliability diagram -- {exp}")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_replicates(replicates: dict, out_path) -> None:
    apply_report_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    names = list(replicates)
    for i, exp in enumerate(names):
        values = [r["f1_pos"] for r in replicates[exp]["per_run"]]
        ax.scatter([i] * len(values), values, color="C0", zorder=3, s=22)
        ax.errorbar(i, replicates[exp]["f1_pos_mean"], yerr=replicates[exp]["f1_pos_std"],
                    color="C3", capsize=6, marker="_", ms=18, zorder=4)
    ax.set_xticks(range(len(names)), names, rotation=15)
    ax.set_ylabel("test F1 (oil_palm)")
    ax.set_title("Seed variability: individual runs (dots) and mean +/- std")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed variability, significance tests and calibration")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    cfg = load_config()
    fig_dir = ensure_dir(cfg["paths"]["figures"])

    replicates = replicate_table(cfg, args.seeds)
    intervals = confidence_intervals(cfg, args.n_boot)
    comparisons = paired_comparisons(cfg, args.n_boot)
    calib = calibration(cfg, ["baseline", "tuned"])

    if calib:
        plot_reliability(calib, fig_dir / "reliability_diagram.png")
    if replicates:
        plot_replicates(replicates, fig_dir / "seed_variability.png")
    save_json({"seeds": args.seeds, "n_boot": args.n_boot, "replicates": replicates,
               "confidence_intervals": intervals, "paired_comparisons": comparisons, "calibration": calib},
              "6_results/logs/statistical_analysis.json")
    LOGGER.info("Written 6_results/logs/statistical_analysis.json")


if __name__ == "__main__":
    main()
