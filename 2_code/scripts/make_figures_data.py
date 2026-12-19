"""Descriptive figures of the dataset and of the training augmentation.

Usage:
    python -m scripts.make_figures_data
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import OilPalmDataset
from src.data.transforms import build_transforms
from src.utils.common import ensure_dir, get_logger, load_config, resolve, set_seed, under
from src.utils.plotting import AMBER, BLUE, CLASS_LABELS, apply_report_style, hide_axes

LOGGER = get_logger(__name__)


def denormalize(tensor: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    """Undo the normalisation so that a tensor can be displayed as an image.

    Returns:
        ``(H, W, 3)`` float array in [0, 1].
    """
    array = tensor.clone()
    for channel, (m, s) in enumerate(zip(mean, std)):
        array[channel] = array[channel] * s + m
    return array.clamp(0, 1).permute(1, 2, 0).numpy()


def figure_examples(cfg: dict, out_dir: Path, n: int = 4, seed: int = 0) -> None:
    """Random tiles of each class, as delivered by the satellite.

    Four columns keep each tile large enough in the printed report for the plantation
    grid, the feature the figure is meant to show, to remain visible.
    """
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]), dtype={"zone": str, "year": str})
    raw_root = resolve(cfg["data"]["raw_root"])
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 5.4))
    for row, label in enumerate((0, 1)):
        sample = manifest[manifest.label == label].sample(n, random_state=seed)
        for col, (_, item) in enumerate(sample.iterrows()):
            ax = axes[row, col]
            ax.imshow(Image.open(under(raw_root, item.path)))
            ax.set_title(f"{item.year} · annotator score {item.score:g}", fontsize=8, pad=4)
            hide_axes(ax)
        axes[row, 0].set_ylabel(CLASS_LABELS[label], fontsize=10)
    fig.suptitle(
        "WiDS 2019 dataset (Planet, 3 m/pixel, Borneo)\n"
        f"top row: tiles labelled {CLASS_LABELS[0]} · bottom row: tiles labelled {CLASS_LABELS[1]}",
        fontsize=10,
    )
    # Explicit row spacing keeps the lower-row titles clear of the upper-row images.
    fig.subplots_adjust(top=0.84, hspace=0.18, wspace=0.06)
    fig.savefig(out_dir / "class_examples.png")
    plt.close(fig)


def figure_augmentations(cfg: dict, out_dir: Path, n: int = 7) -> None:
    """One original tile next to ``n`` realisations of the strong augmentation policy.

    A 2x4 grid rather than a single row keeps each panel large enough for the effect of
    every transform to be visible.
    """
    data_cfg = cfg["data"]
    params = cfg["experiments"]["tuned"]["augment_params"]
    dataset = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "train",
                             build_transforms("train", data_cfg, "strong", params))
    raw = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "train", None)
    index = int(np.where(raw.labels == 1)[0][0])

    cols = 4
    rows = (n + 1 + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows))
    flat = axes.ravel()

    flat[0].imshow(np.asarray(Image.open(resolve(data_cfg["raw_root"]) / raw.paths[index])))
    flat[0].set_title("original tile", fontsize=9, pad=4)
    hide_axes(flat[0])

    # Seeds Python's `random` as well as torch: RandomD4 and SyntheticHaze draw from it.
    set_seed(cfg["seed"])
    for i in range(n):
        image, _ = dataset[index]
        flat[i + 1].imshow(denormalize(image, data_cfg["mean"], data_cfg["std"]))
        flat[i + 1].set_title(f"augmented sample {i + 1}", fontsize=9, pad=4)
        hide_axes(flat[i + 1])
    for ax in flat[n + 1:]:
        ax.set_visible(False)

    fig.suptitle(
        "Training augmentation applied to a single tile\n"
        "RandomD4 → RandomResizedCrop → SyntheticHaze → ColorJitter → RandomErasing",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.86, hspace=0.16, wspace=0.05)
    fig.savefig(out_dir / "augmentation_samples.png")
    plt.close(fig)


def figure_distribution(cfg: dict, out_dir: Path) -> None:
    """Class imbalance, split composition and annotator agreement."""
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]), dtype={"zone": str, "year": str})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    counts = manifest.groupby(["split", "label"]).size().unstack(fill_value=0).loc[["train", "val", "test"]]
    counts.columns = [CLASS_LABELS[c] for c in counts.columns]
    counts.plot(kind="bar", stacked=True, ax=axes[0], color=[BLUE, AMBER], width=0.62)
    axes[0].set_title("Tiles per split and class")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("tiles")
    axes[0].tick_params(axis="x", rotation=0)
    for i, (_, row) in enumerate(counts.iterrows()):
        axes[0].text(i, row.sum() + 200, f"{100 * row.iloc[1] / row.sum():.1f}% positive",
                     ha="center", fontsize=8)
    axes[0].set_ylim(0, counts.sum(axis=1).max() * 1.14)

    axes[1].hist(manifest.score, bins=30, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].set_title("Annotator agreement score")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("score (fraction of annotators agreeing)")
    axes[1].set_ylabel("tiles (log scale)")

    by_year = manifest.groupby(["year", "label"]).size().unstack(fill_value=0)
    by_year.columns = [CLASS_LABELS[c] for c in by_year.columns]
    by_year.plot(kind="bar", ax=axes[2], color=[BLUE, AMBER], width=0.68)
    axes[2].set_title("Tiles per acquisition year")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("tiles")
    axes[2].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(out_dir / "dataset_distribution.png")
    plt.close(fig)


def main() -> None:
    apply_report_style()
    cfg = load_config()
    out_dir = ensure_dir(cfg["paths"]["figures"])
    figure_examples(cfg, out_dir)
    figure_augmentations(cfg, out_dir)
    figure_distribution(cfg, out_dir)
    LOGGER.info("Figures written to %s", out_dir)


if __name__ == "__main__":
    main()
