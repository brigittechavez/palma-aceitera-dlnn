"""Fase 1, paso 4: figuras descriptivas del dataset y de las aumentaciones."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import OilPalmDataset
from src.data.transforms import build_transforms
from src.utils.common import ensure_dir, get_logger, load_config, resolve

LOGGER = get_logger(__name__)
CLASS_NAMES = {0: "sin_palma", 1: "con_palma"}


def denormalize(tensor: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    """Deshace la normalización para poder mostrar el tensor como imagen."""
    array = tensor.clone()
    for channel, (m, s) in enumerate(zip(mean, std)):
        array[channel] = array[channel] * s + m
    return array.clamp(0, 1).permute(1, 2, 0).numpy()


def figure_examples(cfg: dict, out_dir, n: int = 6, seed: int = 0) -> None:
    """Muestra ejemplos de cada clase tal como vienen del satélite."""
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]), dtype={"zone": str, "year": str})
    raw_root = resolve(cfg["data"]["raw_root"])
    fig, axes = plt.subplots(2, n, figsize=(2.1 * n, 5.2), constrained_layout=True)
    for row, label in enumerate((0, 1)):
        sample = manifest[manifest.label == label].sample(n, random_state=seed)
        for col, (_, item) in enumerate(sample.iterrows()):
            ax = axes[row, col]
            ax.imshow(Image.open(raw_root / item.path))
            ax.set_title(f"{item.year} · score {item.score:g}", fontsize=8)
            ax.axis("off")
        axes[row, 0].set_ylabel(CLASS_NAMES[label])
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
    fig.suptitle("Ejemplos del dataset WiDS 2019 (Planet, 3 m/píxel, Borneo)\nfila superior: sin palma · fila inferior: con palma")
    fig.savefig(out_dir / "ejemplos_por_clase.png", dpi=150)
    plt.close(fig)


def figure_augmentations(cfg: dict, out_dir, n: int = 7) -> None:
    """Compara una imagen original con varias realizaciones de la aumentación fuerte."""
    data_cfg = cfg["data"]
    params = cfg["experiments"]["tuned"]["augment_params"]
    dataset = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "train",
                             build_transforms("train", data_cfg, "strong", params))
    raw = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "train", None)
    index = int(np.where(raw.labels == 1)[0][0])

    fig, axes = plt.subplots(1, n + 1, figsize=(2.0 * (n + 1), 2.5))
    axes[0].imshow(np.asarray(Image.open(resolve(data_cfg["raw_root"]) / raw.paths[index])))
    axes[0].set_title("original", fontsize=9)
    axes[0].axis("off")
    torch.manual_seed(cfg["seed"])
    for i in range(n):
        image, _ = dataset[index]
        axes[i + 1].imshow(denormalize(image, data_cfg["mean"], data_cfg["std"]))
        axes[i + 1].set_title(f"aug {i + 1}", fontsize=9)
        axes[i + 1].axis("off")
    fig.suptitle("Aumentaciones del modelo afinado: RandomD4 + RandomResizedCrop + SyntheticHaze + ColorJitter + RandomErasing")
    fig.tight_layout()
    fig.savefig(out_dir / "muestras_aumentacion.png", dpi=150)
    plt.close(fig)


def figure_distribution(cfg: dict, out_dir) -> None:
    """Resume el desbalance, el reparto por split y la confianza de los anotadores."""
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]), dtype={"zone": str, "year": str})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    counts = manifest.groupby(["split", "label"]).size().unstack(fill_value=0).loc[["train", "val", "test"]]
    counts.columns = [CLASS_NAMES[c] for c in counts.columns]
    counts.plot(kind="bar", stacked=True, ax=axes[0], color=["#8fbcd4", "#d98841"])
    axes[0].set_title("Imágenes por split y clase")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=0)
    for i, (_, row) in enumerate(counts.iterrows()):
        axes[0].text(i, row.sum() + 150, f"{100 * row.iloc[1] / row.sum():.1f}% pos", ha="center", fontsize=8)

    axes[1].hist(manifest.score, bins=30, color="#8fbcd4", edgecolor="white")
    axes[1].set_title("Confianza de los anotadores (score)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("score")

    by_year = manifest.groupby(["year", "label"]).size().unstack(fill_value=0)
    by_year.columns = [CLASS_NAMES[c] for c in by_year.columns]
    by_year.plot(kind="bar", ax=axes[2], color=["#8fbcd4", "#d98841"])
    axes[2].set_title("Imágenes por año de la toma")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(out_dir / "distribucion_dataset.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    out_dir = ensure_dir("reports/figures")
    figure_examples(cfg, out_dir)
    figure_augmentations(cfg, out_dir)
    figure_distribution(cfg, out_dir)
    LOGGER.info("Figuras guardadas en %s", out_dir)


if __name__ == "__main__":
    main()
