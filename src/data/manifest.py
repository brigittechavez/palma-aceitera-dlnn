"""Fase 1, paso 2: detección de casi duplicados y split determinista train/val/test.

Dos decisiones de diseño, ambas verificadas empíricamente (ver
``artifacts/logs/inspeccion_dataset.json``):

1. El número del nombre **no** identifica el mismo lugar en 2017 y 2018: la correlación de
   píxeles entre pares con el mismo número es ~0, igual que entre pares aleatorios. Por eso
   no hace falta agrupar por "zona" (la hipótesis inicial quedó refutada).
2. Sí puede haber baldosas solapadas o repetidas dentro del mismo año, así que se agrupan
   los casi duplicados con pHash + union-find y el split se hace **por grupo**, nunca
   partiendo un grupo entre dos conjuntos.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.common import get_logger, load_config, resolve, save_json

LOGGER = get_logger(__name__)


def compute_phashes(paths: list[str], raw_root: Path) -> np.ndarray:
    """pHash de 64 bits de cada imagen, empaquetado como uint64."""
    import imagehash

    out = np.empty(len(paths), dtype=np.uint64)
    for i, rel in enumerate(paths):
        with Image.open(raw_root / rel) as im:
            bits = imagehash.phash(im.convert("RGB")).hash.ravel()
        out[i] = np.packbits(bits).view(">u8")[0]
        if (i + 1) % 5000 == 0:
            LOGGER.info("  pHash %d/%d", i + 1, len(paths))
    return out


def near_duplicate_pairs(hashes: np.ndarray, max_hamming: int, block: int = 2048) -> list[tuple[int, int]]:
    """Pares (i, j), i < j, cuya distancia de Hamming entre pHashes es <= max_hamming."""
    n = len(hashes)
    pairs: list[tuple[int, int]] = []
    for start in range(0, n, block):
        stop = min(start + block, n)
        dist = np.bitwise_count(hashes[start:stop, None] ^ hashes[None, :]).astype(np.int16)
        # Solo el triángulo superior: j > i.
        rows, cols = np.nonzero(dist <= max_hamming)
        rows = rows + start
        keep = cols > rows
        pairs.extend(zip(rows[keep].tolist(), cols[keep].tolist()))
        LOGGER.info("  bloque %d-%d: %d pares acumulados", start, stop, len(pairs))
    return pairs


class UnionFind:
    """Union-find simple para agrupar casi duplicados transitivos."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def grouped_stratified_split(
    df: pd.DataFrame, group_col: str, label_col: str, fractions: dict[str, float], seed: int
) -> pd.Series:
    """Split determinista por grupo y estratificado por etiqueta del grupo.

    Un grupo entero cae siempre en el mismo conjunto. Dentro de cada estrato (grupos
    positivos y grupos negativos) se barajan los grupos con semilla fija y se reparten
    según las fracciones pedidas, lo que mantiene la prevalencia en los tres conjuntos.
    """
    rng = np.random.default_rng(seed)
    # Etiqueta del grupo: positivo si alguna imagen del grupo es positiva.
    group_label = df.groupby(group_col)[label_col].max()
    assignment: dict[Any, str] = {}
    for stratum in sorted(group_label.unique()):
        groups = group_label[group_label == stratum].index.to_numpy()
        groups = groups[rng.permutation(len(groups))]
        n = len(groups)
        n_train = int(round(fractions["train"] * n))
        n_val = int(round(fractions["val"] * n))
        for g in groups[:n_train]:
            assignment[g] = "train"
        for g in groups[n_train : n_train + n_val]:
            assignment[g] = "val"
        for g in groups[n_train + n_val :]:
            assignment[g] = "test"
    return df[group_col].map(assignment)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    raw_root = resolve(cfg["data"]["raw_root"])
    max_hamming = cfg["data"]["leakage"]["max_hamming"]

    catalog = pd.read_csv(resolve("data/splits/catalog.csv"), dtype={"zone": str, "year": str})
    LOGGER.info("Catálogo: %d imágenes, %.2f%% positivas", len(catalog), 100 * catalog.label.mean())

    LOGGER.info("Calculando pHash de %d imágenes...", len(catalog))
    hashes = compute_phashes(catalog.path.tolist(), raw_root)

    LOGGER.info("Buscando casi duplicados (Hamming <= %d)...", max_hamming)
    pairs = near_duplicate_pairs(hashes, max_hamming)

    uf = UnionFind(len(catalog))
    for i, j in pairs:
        uf.union(i, j)
    catalog["dup_group"] = [uf.find(i) for i in range(len(catalog))]

    group_sizes = catalog.dup_group.value_counts()
    multi = group_sizes[group_sizes > 1]
    report: dict[str, Any] = {
        "max_hamming": max_hamming,
        "near_duplicate_pairs": len(pairs),
        "groups_total": int(catalog.dup_group.nunique()),
        "groups_with_more_than_one": int(len(multi)),
        "images_in_multi_groups": int(multi.sum()),
        "largest_group": int(group_sizes.max()),
    }
    # Un grupo con etiquetas contradictorias es señal de ruido de etiquetado.
    conflict = catalog.groupby("dup_group").label.nunique()
    report["groups_with_conflicting_labels"] = int((conflict > 1).sum())

    catalog["split"] = grouped_stratified_split(
        catalog, "dup_group", "label", cfg["data"]["split"], seed
    )

    summary = (
        catalog.groupby("split")
        .agg(n=("label", "size"), positivos=("label", "sum"), tasa_pos=("label", "mean"), score_medio=("score", "mean"))
        .round(4)
    )
    report["split_summary"] = summary.to_dict(orient="index")
    report["split_by_year"] = catalog.pivot_table(index="split", columns="year", values="path", aggfunc="count").to_dict()

    # Verificación: ningún grupo de duplicados queda partido entre conjuntos.
    leaked = catalog.groupby("dup_group").split.nunique()
    report["groups_split_across_sets"] = int((leaked > 1).sum())
    assert report["groups_split_across_sets"] == 0, "Hay grupos de duplicados repartidos entre splits"

    out = resolve(cfg["data"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out, index=False)
    save_json(report, "artifacts/logs/split_manifest_report.json")

    LOGGER.info("Manifiesto guardado en %s", out)
    LOGGER.info("\n%s", summary.to_string())
    for key in ("near_duplicate_pairs", "groups_with_more_than_one", "images_in_multi_groups",
                "largest_group", "groups_with_conflicting_labels", "groups_split_across_sets"):
        LOGGER.info("  %s: %s", key, report[key])


if __name__ == "__main__":
    main()
