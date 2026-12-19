"""Spatial probability map: where the classifier believes oil palm is, and how strongly.

Grad-CAM answers "which pixels of this tile raised the score?" and is an interpretability
tool. This script answers a different, operational question: "across an area, which cells
does the model flag, and with what confidence?" The output is the product view of the
classifier, the layer an analyst would open in a GIS.

It can only be produced for the Peruvian Amazon patches. The WiDS Borneo tiles carry no
coordinates at all (``traininglabels.csv`` holds only ``image_id``, ``has_oilpalm`` and
``score``, and the JPEG files have no EXIF), so they cannot be placed on a map. The
cross-domain patches are cut from the Descals et al. (2021) grid and each one stores the
centre of its 768 m cell, which is what makes this figure possible.

Two honest caveats are printed on the figure itself:

* the patches are a class-balanced sample (300 per class), not an exhaustive sweep, so the
  density of points is not the density of plantations;
* the model was trained on Planet imagery at 3 m and these patches are Sentinel-2 at 10 m,
  so the probabilities are out of domain. Colour standardisation to the source statistics
  is applied in a second panel, which is the no-label adaptation of the cross-domain study.

Usage:
    python -m scripts.make_probability_map
    python -m scripts.make_probability_map --experiment tuned --region peru_amazon
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from src.evaluation.inference import (
    load_rgb, load_trained_model, match_channel_moments, predict_proba,
)
from src.train.metrics import compute_metrics, roc_auc
from src.utils.common import ensure_dir, get_logger, load_config, resolve, save_json, under
from src.utils.plotting import apply_report_style

LOGGER = get_logger(__name__)

#: White to deep amber: low probability stays quiet, flagged cells read immediately.
PROB_CMAP = LinearSegmentedColormap.from_list(
    "palm_probability", ["#f3f1ec", "#e8d5a8", "#d98841", "#a6342b"]
)


def source_channel_moments(cfg: dict, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std (0-255) of a sample of WiDS training tiles."""
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]))
    train = manifest[manifest.split == "train"].sample(n, random_state=seed)
    root = resolve(cfg["data"]["raw_root"])
    stack = np.stack([load_rgb(under(root, p)) for p in train.path]).astype(np.float32)
    return stack.mean(axis=(0, 1, 2)), stack.std(axis=(0, 1, 2))


def draw_panel(ax, frame: pd.DataFrame, probs: np.ndarray, threshold: float, title: str,
               bounds: tuple[float, float, float, float] | None = None) -> None:
    """Scatter the cells at their coordinates, filled by probability, outlined by truth."""
    if bounds:
        lon_min, lon_max, lat_min, lat_max = bounds
        keep = ((frame.lon >= lon_min) & (frame.lon <= lon_max)
                & (frame.lat >= lat_min) & (frame.lat <= lat_max)).to_numpy()
        frame, probs = frame[keep], probs[keep]

    truth = frame.label.to_numpy()
    size = 95 if bounds else 34
    # Outline encodes the reference map, fill encodes the model: a dark dot inside a thin
    # outline is a miss, a dark dot inside a thick outline is a hit.
    for value, edge, width, name in ((1, "#1f2d24", 1.1, "map: oil palm"),
                                     (0, "#9aa6a0", 0.5, "map: no oil palm")):
        mask = truth == value
        if not mask.any():
            continue
        ax.scatter(frame.lon[mask], frame.lat[mask], c=probs[mask], cmap=PROB_CMAP,
                   vmin=0, vmax=1, s=size, linewidths=width, edgecolors=edge,
                   marker="s" if bounds else "o", label=name, zorder=3 if value else 2)

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

    flagged = int((probs >= threshold).sum())
    ax.text(0.02, 0.02, f"{flagged} of {len(probs)} cells flagged at p $\\geq$ {threshold:.2f}",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#dbe3e8", alpha=0.9))


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial probability map of the classifier")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--region", default="peru_amazon")
    parser.add_argument("--moment-samples", type=int, default=200,
                        help="WiDS tiles used to estimate the source colour statistics")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    apply_report_style()
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root = resolve(cfg["crossdomain"]["root"])
    frame = pd.read_csv(root / args.region / "manifest.csv").reset_index(drop=True)
    LOGGER.info("%s: %d cells over %d map tiles", args.region, len(frame), frame.map_tile.nunique())

    images = [load_rgb(root / p) for p in frame.path]
    model = load_trained_model(cfg, args.experiment, device=device)

    probs_raw = predict_proba(model, images, cfg["data"], device=device)
    mean, std = source_channel_moments(cfg, args.moment_samples, args.seed)
    probs_std = predict_proba(model, match_channel_moments(images, mean, std),
                              cfg["data"], device=device)

    labels = frame.label.to_numpy()
    results = resolve(f"6_results/logs/{args.experiment}_results.json")
    threshold = 0.5
    if results.exists():
        import json
        threshold = float(json.loads(results.read_text(encoding="utf-8"))["threshold"])

    report = {"region": args.region, "experiment": args.experiment, "cells": int(len(frame)),
              "map_tiles": int(frame.map_tile.nunique()), "source_threshold": threshold}
    for name, probs in (("raw", probs_raw), ("colour_standardised", probs_std)):
        m = compute_metrics(labels, probs, threshold)
        report[name] = {"roc_auc": round(roc_auc(labels, probs), 4),
                        "f1_pos": round(m["f1_pos"], 4), "recall_pos": round(m["recall_pos"], 4),
                        "precision_pos": round(m["precision_pos"], 4),
                        "flagged": int((probs >= threshold).sum()),
                        "mean_prob_palm": round(float(probs[labels == 1].mean()), 4),
                        "mean_prob_no_palm": round(float(probs[labels == 0].mean()), 4)}
        LOGGER.info("%-20s ROC-AUC %.4f | F1 %.4f | flagged %d",
                    name, report[name]["roc_auc"], report[name]["f1_pos"], report[name]["flagged"])

    # The densest map tile gives the zoom panel: enough cells for the pattern to be visible.
    busiest = frame.map_tile.value_counts().idxmax()
    sub = frame[frame.map_tile == busiest]
    pad = 0.02
    bounds = (sub.lon.min() - pad, sub.lon.max() + pad, sub.lat.min() - pad, sub.lat.max() + pad)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.3))
    # The margins are set before the colour bar is added, because a later call to
    # subplots_adjust would undo the space the bar reserves for itself.
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.055, right=0.90, wspace=0.28)
    draw_panel(axes[0], frame, probs_raw, threshold,
               "Model output as delivered\n(trained on Planet 3 m, applied to Sentinel-2 10 m)")
    draw_panel(axes[1], frame, probs_std, threshold,
               "After colour standardisation\n(no target labels used)")
    draw_panel(axes[2], frame, probs_std, threshold,
               f"Zoom on map tile {busiest}\n768 m cells, colour standardised", bounds=bounds)

    cax = fig.add_axes([0.925, 0.12, 0.014, 0.66])
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=PROB_CMAP), cax=cax)
    bar.set_label("predicted probability of oil palm")

    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="#f3f1ec",
                      markeredgecolor="#1f2d24", markeredgewidth=1.1, markersize=8,
                      label="reference map: oil palm"),
               Line2D([], [], marker="o", linestyle="", markerfacecolor="#f3f1ec",
                      markeredgecolor="#9aa6a0", markeredgewidth=0.5, markersize=8,
                      label="reference map: no oil palm")]
    axes[0].legend(handles=handles, loc="upper left", fontsize=8, frameon=True,
                   facecolor="white", edgecolor="#dbe3e8", framealpha=0.92)

    fig.suptitle(
        "Where the classifier flags oil palm in the Peruvian Amazon, and how strongly\n"
        "Each marker is one 768 m x 768 m cell. Cells are a class-balanced sample "
        "(300 per class), not an exhaustive sweep, so point density is not plantation density. "
        "Reference labels: Descals et al. (2021).",
        fontsize=10, y=0.97)

    out = ensure_dir("6_results/figures") / f"probability_map_{args.region}.png"
    fig.savefig(out)
    plt.close(fig)
    save_json(report, f"6_results/logs/probability_map_{args.region}.json")
    LOGGER.info("Figure written to %s", out)


if __name__ == "__main__":
    main()
