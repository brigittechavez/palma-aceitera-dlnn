"""Dataset propio de PyTorch para el conjunto WiDS 2019 de palma aceitera."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.io import decode_image

from src.utils.common import load_config, resolve


class OilPalmDataset(Dataset):
    """Lee las baldosas satelitales listadas en el manifiesto de splits.

    El manifiesto (``data/splits/split_manifest.csv``) es la única fuente de verdad: fija
    qué imagen pertenece a qué conjunto, de modo que el split es reproducible y auditable
    sin depender del orden del sistema de archivos.

    Args:
        manifest: ruta del CSV de splits.
        raw_root: carpeta raíz de las imágenes.
        split: ``"train"``, ``"val"`` o ``"test"``; ``None`` carga todo.
        transform: transformaciones a aplicar al tensor de la imagen.
        min_score: descarta filas con confianza de anotador menor al umbral (solo útil en train).
    """

    def __init__(
        self,
        manifest: str | Path,
        raw_root: str | Path,
        split: str | None = None,
        transform: Any = None,
        min_score: float = 0.0,
    ) -> None:
        self.raw_root = Path(resolve(raw_root))
        frame = pd.read_csv(resolve(manifest), dtype={"zone": str, "year": str})
        if split is not None:
            frame = frame[frame.split == split]
        if min_score > 0:
            frame = frame[frame.score >= min_score]
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.paths = self.frame.path.tolist()
        self.labels = self.frame.label.to_numpy()
        self.scores = self.frame.score.to_numpy()

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = self.raw_root / self.paths[index]
        try:
            image = decode_image(str(path), mode="RGB")
        except Exception:  # pragma: no cover - respaldo para JPEG poco comunes
            image = torch.from_numpy(
                __import__("numpy").asarray(Image.open(path).convert("RGB"))
            ).permute(2, 0, 1)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])

    @property
    def class_counts(self) -> dict[int, int]:
        """Número de imágenes por clase."""
        return {int(k): int(v) for k, v in pd.Series(self.labels).value_counts().items()}

    def class_weights(self) -> torch.Tensor:
        """Pesos inversamente proporcionales a la frecuencia, para la CrossEntropy."""
        counts = pd.Series(self.labels).value_counts().sort_index().to_numpy()
        weights = counts.sum() / (len(counts) * counts)
        return torch.tensor(weights, dtype=torch.float32)

    def sampler(self) -> WeightedRandomSampler:
        """Muestreador que equilibra las clases dentro de cada época."""
        counts = pd.Series(self.labels).value_counts().sort_index().to_numpy()
        per_sample = (1.0 / counts)[self.labels]
        return WeightedRandomSampler(per_sample.tolist(), num_samples=len(self), replacement=True)


def build_dataloader(
    dataset: OilPalmDataset,
    loader_cfg: dict,
    shuffle: bool = False,
    sampler: Any = None,
    drop_last: bool = False,
    num_workers: int | None = None,
    persistent: bool | None = None,
) -> DataLoader:
    """Crea un DataLoader con los parámetros de rendimiento del config.

    ``num_workers`` y ``persistent`` permiten sobrescribir el config: los DataLoaders de
    validación y test usan menos procesos, porque cada proceso trabajador importa torch y
    en un equipo con poca RAM libre tener tres loaders persistentes a la vez la agota.
    """
    workers = int(loader_cfg["num_workers"] if num_workers is None else num_workers)
    keep_alive = loader_cfg.get("persistent_workers", False) if persistent is None else persistent
    return DataLoader(
        dataset,
        batch_size=int(loader_cfg["batch_size"]),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=bool(loader_cfg["pin_memory"]),
        persistent_workers=bool(keep_alive) and workers > 0,
        drop_last=drop_last,
        prefetch_factor=int(loader_cfg.get("prefetch_factor", 2)) if workers > 0 else None,
    )


def build_splits(cfg: dict | None = None, augment: str = "minimal", params: dict | None = None):
    """Devuelve los tres datasets (train/val/test) ya con sus transformaciones."""
    from src.data.transforms import build_transforms

    cfg = cfg or load_config()
    data_cfg = cfg["data"]
    train = OilPalmDataset(
        data_cfg["manifest"], data_cfg["raw_root"], "train",
        build_transforms("train", data_cfg, augment, params), data_cfg.get("min_score_train", 0.0),
    )
    val = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    test = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))
    return train, val, test
