"""Cross-domain study: does the Borneo model transfer to the Peruvian Amazon?

The drop from the in-domain test set to the Peruvian Amazon is decomposed into a
chain of controlled shifts, each adding one factor to the previous one:

====  ==========================  =========  ==========  ============  ===========
Step  Evaluation set              Region     Sensor      Resolution    Labels
====  ==========================  =========  ==========  ============  ===========
D0    WiDS test split             Borneo     Planet      3 m           annotators
D1    WiDS test, degraded         Borneo     Planet      10 m (sim.)   annotators
D2    Borneo control              Borneo     Sentinel-2  10 m          oil palm map
D3    Peruvian Amazon             Peru       Sentinel-2  10 m          oil palm map
====  ==========================  =========  ==========  ============  ===========

D0 -> D1 isolates resolution, D1 -> D2 the sensor/radiometry (and label source), and
D2 -> D3 the geography alone, because D2 and D3 share sensor, resolution, processing
and label source.

Two adaptation strategies are then evaluated on held-out Peruvian map tiles
(a spatial split, so neighbouring patches never leak between adaptation and test):

* colour standardisation of the target domain to the training statistics (no labels);
* few-shot fine-tuning with k labelled Peruvian patches (k in ``--shots``), repeated
  over several random draws.

ROC-AUC is the primary metric because it does not depend on class prevalence, which is
11 % in D0/D1 and 50 % in the balanced D2/D3 sets.

Usage:
    python -m scripts.evaluate_crossdomain
    python -m scripts.evaluate_crossdomain --experiments baseline tuned --shots 16 32 64 128
"""
from __future__ import annotations

import argparse
import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.transforms import build_transforms
from src.evaluation.inference import (
    degrade_resolution, load_rgb, load_trained_model, match_channel_moments, predict_proba, to_tensor_batch,
)
from src.evaluation.statistics import bootstrap_ci, expected_calibration_error
from src.gradcam.gradcam import GradCAM, overlay_heatmap
from src.models.factory import feature_module
from src.train.metrics import average_precision, best_threshold, compute_metrics, roc_auc
from src.utils.common import ensure_dir, get_logger, load_config, read_json, resolve, save_json, set_seed, under
from src.utils.plotting import apply_report_style

LOGGER = get_logger(__name__, log_file="6_results/logs/crossdomain_eval_run.log")

DOMAIN_LABELS = {
    "D0_wids_planet_3m": "D0  WiDS test (Planet, 3 m)",
    "D1_wids_planet_10m": "D1  WiDS test degraded to 10 m",
    "D2_borneo_s2": "D2  Borneo, Sentinel-2",
    "D3_peru_s2": "D3  Peruvian Amazon, Sentinel-2",
}


# ----------------------------------------------------------------------------- data
def load_wids_test(cfg: dict, limit: int | None, seed: int) -> pd.DataFrame:
    """WiDS test split (optionally a class-stratified subsample, for speed)."""
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]))
    test = manifest[manifest.split == "test"]
    if limit and limit < len(test):
        test = test.groupby("label", group_keys=False).apply(
            lambda g: g.sample(int(round(limit * len(g) / len(test))), random_state=seed))
    root = resolve(cfg["data"]["raw_root"])
    return test.assign(abs_path=[str(under(root, p)) for p in test.path]).reset_index(drop=True)


def load_region(cfg: dict, region: str) -> pd.DataFrame:
    root = resolve(cfg["crossdomain"]["root"])
    frame = pd.read_csv(root / region / "manifest.csv")
    return frame.assign(abs_path=[str(under(root, p)) for p in frame.path])


def wids_channel_moments(cfg: dict, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std (0-255 scale) of a random sample of WiDS training tiles."""
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]))
    train = manifest[manifest.split == "train"].sample(n, random_state=seed)
    root = resolve(cfg["data"]["raw_root"])
    stack = np.stack([load_rgb(under(root, p)) for p in train.path]).astype(np.float32)
    return stack.mean(axis=(0, 1, 2)), stack.std(axis=(0, 1, 2))


def spatial_split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a region by oil palm map tile (100 km blocks) into adaptation and evaluation halves.

    Tiles are assigned greedily, largest first, to whichever half has fewer positives,
    which balances the positives while keeping every tile entirely on one side.
    """
    rng = np.random.default_rng(seed)
    stats = frame.groupby("map_tile").label.agg(["sum", "count"]).reset_index()
    stats = stats.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).sort_values("sum", ascending=False)
    halves: dict[str, list[str]] = {"adapt": [], "eval": []}
    pos = {"adapt": 0, "eval": 0}
    for row in stats.itertuples():
        side = "adapt" if pos["adapt"] <= pos["eval"] else "eval"
        halves[side].append(row.map_tile)
        pos[side] += row.sum
    return (frame[frame.map_tile.isin(halves["adapt"])].reset_index(drop=True),
            frame[frame.map_tile.isin(halves["eval"])].reset_index(drop=True))


# -------------------------------------------------------------------------- metrics
def summarise(labels: np.ndarray, probs: np.ndarray, threshold: float, n_boot: int, seed: int) -> dict:
    """Metrics at the source threshold plus bootstrap CIs of the ranking metrics."""
    m = compute_metrics(labels, probs, threshold)
    specificity = m["tn"] / max(m["tn"] + m["fp"], 1)
    return {
        "n": int(len(labels)), "positives": int(labels.sum()),
        "roc_auc": bootstrap_ci(labels, probs, roc_auc, n_boot, seed=seed),
        "pr_auc": bootstrap_ci(labels, probs, average_precision, n_boot, seed=seed),
        "threshold": threshold,
        "f1_pos": m["f1_pos"], "recall_pos": m["recall_pos"], "precision_pos": m["precision_pos"],
        "specificity": specificity, "balanced_accuracy": (m["recall_pos"] + specificity) / 2,
        "ece": expected_calibration_error(labels, probs),
        "mean_prob_pos": float(probs[labels == 1].mean()), "mean_prob_neg": float(probs[labels == 0].mean()),
    }


# ---------------------------------------------------------------------- adaptation
def fine_tune(model: torch.nn.Module, images: list[np.ndarray], labels: np.ndarray, cfg: dict,
              device: torch.device, epochs: int, lr: float, seed: int) -> torch.nn.Module:
    """Fine-tune a copy of the model on a few labelled target-domain patches.

    The training augmentation of the tuned recipe is reused; with so few samples the
    whole network is updated with a small learning rate, which in preliminary checks
    adapted faster than training the head alone while staying stable.
    """
    set_seed(seed)
    exp_cfg = cfg["experiments"]["tuned"]
    transform = build_transforms("train", cfg["data"], exp_cfg["augment"], exp_cfg.get("augment_params"))
    tuned = copy.deepcopy(model).to(device).train()
    optimizer = torch.optim.AdamW(tuned.parameters(), lr=lr, weight_decay=1e-2)
    tensors = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1) for im in images]
    targets = torch.as_tensor(labels, dtype=torch.long)
    batch = 16
    for _ in range(epochs):
        order = torch.randperm(len(tensors))
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            x = torch.stack([transform(tensors[i]) for i in idx]).to(device)
            loss = torch.nn.functional.cross_entropy(tuned(x), targets[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return tuned.eval()


def stratified_draw(labels: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of k samples, half from each class."""
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    half = k // 2
    return np.concatenate([rng.choice(pos, min(half, len(pos)), replace=False),
                           rng.choice(neg, min(k - half, len(neg)), replace=False)])


# --------------------------------------------------------------------------- figures
def plot_examples(domains: dict[str, dict], out_path) -> None:
    """Grid of positive and negative examples from every domain."""
    apply_report_style()
    fig, axes = plt.subplots(4, 6, figsize=(13, 9.2))
    rng = np.random.default_rng(0)
    for r, (key, dom) in enumerate(domains.items()):
        for c in range(6):
            label = 1 if c < 3 else 0
            idx = rng.choice(np.flatnonzero(dom["labels"] == label))
            ax = axes[r, c]
            ax.imshow(dom["images"][idx])
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title("oil_palm" if label else "no_oil_palm", fontsize=10)
        axes[r, 0].set_ylabel(DOMAIN_LABELS[key].split("  ")[1], fontsize=9)
    fig.suptitle("Evaluation domains (each tile covers 768 m x 768 m)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_shift_chain(results: dict, adaptation: dict, out_path) -> None:
    """ROC-AUC along the shift chain (with 95 % CI) and the few-shot adaptation curve."""
    apply_report_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    keys = list(DOMAIN_LABELS)
    width = 0.8 / len(results)
    for i, (exp, per_domain) in enumerate(results.items()):
        est = [per_domain[k]["roc_auc"]["estimate"] for k in keys]
        lo = [per_domain[k]["roc_auc"]["estimate"] - per_domain[k]["roc_auc"]["low"] for k in keys]
        hi = [per_domain[k]["roc_auc"]["high"] - per_domain[k]["roc_auc"]["estimate"] for k in keys]
        x = np.arange(len(keys)) + (i - (len(results) - 1) / 2) * width
        ax1.bar(x, est, width, yerr=[lo, hi], capsize=3, label=exp)
    ax1.axhline(0.5, color="grey", lw=1, ls="--")
    ax1.set_xticks(np.arange(len(keys)), [k.split("_")[0] for k in keys])
    ax1.set_ylim(0.4, 1.02)
    ax1.set_ylabel("ROC-AUC (95% bootstrap CI)")
    ax1.set_title("Shift chain: resolution -> sensor -> geography")
    ax1.legend(loc="lower left")

    shots = sorted(int(k) for k in adaptation["few_shot"])
    mean = [adaptation["few_shot"][str(k)]["roc_auc_mean"] for k in shots]
    std = [adaptation["few_shot"][str(k)]["roc_auc_std"] for k in shots]
    ax2.errorbar(shots, mean, yerr=std, marker="o", capsize=3, label="few-shot fine-tuning")
    ax2.axhline(adaptation["zero_shot"]["roc_auc"]["estimate"], color="C3", ls="--", label="zero-shot")
    ax2.axhline(adaptation["colour_standardised"]["roc_auc"]["estimate"], color="C2", ls=":",
                label="colour standardisation")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(shots, [str(s) for s in shots])
    ax2.set_xlabel("labelled Peruvian patches (k)")
    ax2.set_ylabel("ROC-AUC on held-out Peruvian tiles")
    ax2.set_title("Adapting to the Peruvian Amazon")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gradcam(model, images, labels, probs, cfg, device, out_path, n: int = 4) -> None:
    """Grad-CAM on the most confident hits and the worst misses in the Peruvian Amazon."""
    apply_report_style()
    order_pos = np.argsort(-probs)
    hits = [i for i in order_pos if labels[i] == 1][:n // 2]
    misses = [i for i in np.argsort(probs) if labels[i] == 1][:n // 2]
    false_pos = [i for i in order_pos if labels[i] == 0][:n // 2]
    chosen = [("true positive", i) for i in hits] + [("missed plantation", i) for i in misses] + \
             [("false positive", i) for i in false_pos]
    arch = cfg["experiments"]["tuned"]["arch"]
    fig, axes = plt.subplots(2, len(chosen), figsize=(2.6 * len(chosen), 5.6))
    with GradCAM(model, feature_module(model, arch)) as cam:
        for c, (kind, idx) in enumerate(chosen):
            maps, _ = cam(to_tensor_batch([images[idx]], cfg["data"]).to(device), class_index=1)
            heat = maps[0]
            axes[0, c].imshow(images[idx])
            axes[1, c].imshow(overlay_heatmap(images[idx], heat))
            axes[0, c].set_title(f"{kind}\np(oil_palm)={probs[idx]:.2f}", fontsize=9)
            for ax in axes[:, c]:
                ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Grad-CAM in the Peruvian Amazon (Sentinel-2, zero-shot tuned model)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-domain evaluation (Borneo -> Peruvian Amazon)")
    parser.add_argument("--experiments", nargs="+", default=["baseline", "tuned"])
    parser.add_argument("--wids-limit", type=int, default=None, help="subsample the WiDS test split")
    parser.add_argument("--shots", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--repeats", type=int, default=5, help="random draws per few-shot budget")
    parser.add_argument("--ft-epochs", type=int, default=10)
    parser.add_argument("--ft-lr", type=float, default=1e-4)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Evaluation sets ------------------------------------------------------------
    wids = load_wids_test(cfg, args.wids_limit, seed)
    wids_images = [load_rgb(p) for p in wids.abs_path]
    borneo, peru = load_region(cfg, "borneo_control"), load_region(cfg, "peru_amazon")
    domains = {
        "D0_wids_planet_3m": {"images": wids_images, "labels": wids.label.to_numpy()},
        "D1_wids_planet_10m": {"images": [degrade_resolution(im) for im in wids_images], "labels": wids.label.to_numpy()},
        "D2_borneo_s2": {"images": [load_rgb(p) for p in borneo.abs_path], "labels": borneo.label.to_numpy()},
        "D3_peru_s2": {"images": [load_rgb(p) for p in peru.abs_path], "labels": peru.label.to_numpy()},
    }
    for key, dom in domains.items():
        LOGGER.info("%-20s n=%d positives=%d", key, len(dom["labels"]), int(dom["labels"].sum()))
    fig_dir = ensure_dir(cfg["paths"]["figures"])
    plot_examples(domains, fig_dir / "crossdomain_examples.png")

    # Shift chain ------------------------------------------------------------------
    results: dict[str, dict] = {}
    probs_cache: dict[tuple[str, str], np.ndarray] = {}
    for exp in args.experiments:
        model = load_trained_model(cfg, exp, device=device)
        threshold = (read_json(f"6_results/logs/{exp}_results.json") or {}).get("threshold", 0.5)
        results[exp] = {}
        for key, dom in domains.items():
            probs = predict_proba(model, dom["images"], cfg["data"], device)
            probs_cache[(exp, key)] = probs
            results[exp][key] = summarise(dom["labels"], probs, threshold, args.n_boot, seed)
            r = results[exp][key]
            LOGGER.info("[%s] %-20s ROC-AUC %.3f [%.3f, %.3f] | recall %.3f | specificity %.3f",
                        exp, key, r["roc_auc"]["estimate"], r["roc_auc"]["low"], r["roc_auc"]["high"],
                        r["recall_pos"], r["specificity"])

    # Adaptation on held-out Peruvian tiles (tuned model) ----------------------------
    model = load_trained_model(cfg, "tuned", device=device)
    threshold = (read_json("6_results/logs/tuned_results.json") or {}).get("threshold", 0.5)
    adapt_df, eval_df = spatial_split(peru, seed)
    index = {p: i for i, p in enumerate(peru.path)}
    peru_images = domains["D3_peru_s2"]["images"]
    adapt_imgs = [peru_images[index[p]] for p in adapt_df.path]
    eval_imgs = [peru_images[index[p]] for p in eval_df.path]
    adapt_y, eval_y = adapt_df.label.to_numpy(), eval_df.label.to_numpy()
    LOGGER.info("Spatial split: adaptation tiles %s (%d patches) | evaluation tiles %s (%d patches)",
                sorted(adapt_df.map_tile.unique()), len(adapt_df), sorted(eval_df.map_tile.unique()), len(eval_df))

    zero = predict_proba(model, eval_imgs, cfg["data"], device)
    # Threshold re-selection on the adaptation tiles: labels used only for the cut-off.
    adapt_zero = predict_proba(model, adapt_imgs, cfg["data"], device)
    local_threshold, _ = best_threshold(adapt_y, adapt_zero, "f1_pos")
    mean, std = wids_channel_moments(cfg, 2000, seed)
    standardised = predict_proba(model, match_channel_moments(eval_imgs, mean, std), cfg["data"], device)

    adaptation = {
        "adaptation_tiles": sorted(adapt_df.map_tile.unique()),
        "evaluation_tiles": sorted(eval_df.map_tile.unique()),
        "zero_shot": summarise(eval_y, zero, threshold, args.n_boot, seed),
        "zero_shot_local_threshold": summarise(eval_y, zero, local_threshold, args.n_boot, seed),
        "colour_standardised": summarise(eval_y, standardised, threshold, args.n_boot, seed),
        "few_shot": {},
    }
    rng = np.random.default_rng(seed)
    for k in args.shots:
        if k > len(adapt_y):
            continue
        aucs, f1s = [], []
        for rep in range(args.repeats):
            idx = stratified_draw(adapt_y, k, rng)
            ft = fine_tune(model, [adapt_imgs[i] for i in idx], adapt_y[idx], cfg, device,
                           args.ft_epochs, args.ft_lr, seed + rep)
            probs = predict_proba(ft, eval_imgs, cfg["data"], device)
            # The threshold is re-selected on the k labelled shots themselves (no eval labels).
            shot_probs = predict_proba(ft, [adapt_imgs[i] for i in idx], cfg["data"], device)
            thr, _ = best_threshold(adapt_y[idx], shot_probs, "f1_pos")
            aucs.append(roc_auc(eval_y, probs))
            f1s.append(compute_metrics(eval_y, probs, thr)["f1_pos"])
            del ft
            torch.cuda.empty_cache()
        adaptation["few_shot"][str(k)] = {
            "repeats": args.repeats, "roc_auc_mean": float(np.mean(aucs)), "roc_auc_std": float(np.std(aucs)),
            "f1_pos_mean": float(np.mean(f1s)), "f1_pos_std": float(np.std(f1s)), "roc_auc_runs": aucs,
        }
        LOGGER.info("few-shot k=%3d | ROC-AUC %.3f +/- %.3f | F1 %.3f +/- %.3f",
                    k, np.mean(aucs), np.std(aucs), np.mean(f1s), np.std(f1s))

    LOGGER.info("Zero-shot on evaluation tiles: ROC-AUC %.3f | colour standardisation: %.3f",
                adaptation["zero_shot"]["roc_auc"]["estimate"], adaptation["colour_standardised"]["roc_auc"]["estimate"])

    plot_shift_chain(results, adaptation, fig_dir / "crossdomain_shift_chain.png")
    plot_gradcam(model, peru_images, domains["D3_peru_s2"]["labels"], probs_cache[("tuned", "D3_peru_s2")],
                 cfg, device, fig_dir / "crossdomain_gradcam_peru.png")
    save_json({"domains": {k: DOMAIN_LABELS[k] for k in DOMAIN_LABELS}, "shift_chain": results,
               "adaptation": adaptation, "settings": vars(args)}, "6_results/logs/crossdomain_results.json")
    LOGGER.info("Results written to 6_results/logs/crossdomain_results.json")


if __name__ == "__main__":
    main()
