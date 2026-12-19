"""PyTorch dataset for the WiDS Datathon 2019 oil palm imagery."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.io import decode_image

from src.utils.common import load_config, resolve, under


class OilPalmDataset(Dataset):
    """Satellite tiles listed in the split manifest.

    The manifest (``1_data/splits/split_manifest.csv``) is the single source of truth for
    split membership, so the partition is reproducible and auditable and never depends
    on file-system ordering.

    Args:
        manifest: path of the split CSV.
        raw_root: root folder of the images.
        split: ``"train"``, ``"val"`` or ``"test"``; ``None`` loads every row.
        transform: transform applied to the image tensor.
        min_score: drop rows whose annotator agreement score is below this value
            (intended for the training split only).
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
        path = under(self.raw_root, self.paths[index])
        try:
            image = decode_image(str(path), mode="RGB")
        except Exception:  # pragma: no cover - fallback for uncommon JPEG variants
            image = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])

    @property
    def class_counts(self) -> dict[int, int]:
        """Number of images per class index."""
        return {int(k): int(v) for k, v in pd.Series(self.labels).value_counts().items()}

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency class weights for the cross-entropy loss."""
        counts = pd.Series(self.labels).value_counts().sort_index().to_numpy()
        weights = counts.sum() / (len(counts) * counts)
        return torch.tensor(weights, dtype=torch.float32)

    def sampler(self) -> WeightedRandomSampler:
        """Sampler that balances the classes within each epoch."""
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
    """Create a DataLoader with the performance settings of the configuration.

    Args:
        dataset: dataset to wrap.
        loader_cfg: the ``loader`` section of the configuration.
        shuffle: shuffle every epoch (ignored when ``sampler`` is given).
        sampler: optional sampler, e.g. :meth:`OilPalmDataset.sampler`.
        drop_last: drop the last incomplete batch.
        num_workers: override ``loader_cfg["num_workers"]``. Evaluation loaders use
            fewer workers because each worker process imports torch, and several
            persistent loaders alive at once can exhaust host memory.
        persistent: override ``loader_cfg["persistent_workers"]``.

    Returns:
        The configured DataLoader.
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
    """Return the train, validation and test datasets with their transforms attached.

    Args:
        cfg: full configuration; loaded from disk when ``None``.
        augment: training augmentation policy (``"minimal"`` or ``"strong"``).
        params: parameters of the strong augmentation policy.

    Returns:
        Tuple ``(train, val, test)`` of :class:`OilPalmDataset`.
    """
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
