"""Near-duplicate detection and deterministic train/validation/test split.

Two design decisions, both verified empirically (see
``6_results/logs/dataset_inspection.json``):

1. The numeric part of a file name does **not** identify the same location in 2017 and
   2018: the pixel correlation between same-number pairs is ~0, as for random pairs.
   Grouping by "zone" is therefore unnecessary.
2. Overlapping or repeated tiles can occur within the same year, so near duplicates are
   grouped with pHash + union-find and the split is performed **by group**: a group is
   never divided between two subsets.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.common import get_logger, load_config, resolve, save_json, under

LOGGER = get_logger(__name__)


def compute_phashes(paths: list[str], raw_root: Path) -> np.ndarray:
    """Compute the 64-bit perceptual hash of every image.

    Args:
        paths: image paths relative to ``raw_root``.
        raw_root: image root folder.

    Returns:
        Array of hashes packed as ``uint64``.
    """
    import imagehash

    out = np.empty(len(paths), dtype=np.uint64)
    for i, rel in enumerate(paths):
        with Image.open(under(raw_root, rel)) as im:
            bits = imagehash.phash(im.convert("RGB")).hash.ravel()
        out[i] = np.packbits(bits).view(">u8")[0]
        if (i + 1) % 5000 == 0:
            LOGGER.info("  pHash %d/%d", i + 1, len(paths))
    return out


def near_duplicate_pairs(hashes: np.ndarray, max_hamming: int, block: int = 2048) -> list[tuple[int, int]]:
    """Find all pairs ``(i, j)``, ``i < j``, whose pHash Hamming distance is ``<= max_hamming``.

    The distance matrix is computed in row blocks to bound memory usage.

    Args:
        hashes: packed pHashes from :func:`compute_phashes`.
        max_hamming: maximum Hamming distance that counts as a near duplicate.
        block: number of rows per block.

    Returns:
        List of index pairs.
    """
    n = len(hashes)
    pairs: list[tuple[int, int]] = []
    for start in range(0, n, block):
        stop = min(start + block, n)
        dist = np.bitwise_count(hashes[start:stop, None] ^ hashes[None, :]).astype(np.int16)
        # Upper triangle only: j > i.
        rows, cols = np.nonzero(dist <= max_hamming)
        rows = rows + start
        keep = cols > rows
        pairs.extend(zip(rows[keep].tolist(), cols[keep].tolist()))
        LOGGER.info("  block %d-%d: %d pairs so far", start, stop, len(pairs))
    return pairs


class UnionFind:
    """Disjoint-set structure that groups transitively connected near duplicates."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        """Return the representative of ``x`` (with path halving)."""
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        """Merge the sets that contain ``a`` and ``b``."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def grouped_stratified_split(
    df: pd.DataFrame, group_col: str, label_col: str, fractions: dict[str, float], seed: int
) -> pd.Series:
    """Deterministic split by group, stratified by group label.

    A whole group always lands in the same subset. Within each stratum (positive and
    negative groups) the groups are shuffled with a fixed seed and allocated according
    to the requested fractions, which preserves the class prevalence in all three subsets.

    Args:
        df: catalogue with one row per image.
        group_col: column holding the group identifier.
        label_col: column holding the binary label.
        fractions: mapping with ``train``, ``val`` (and implicitly ``test``) fractions.
        seed: random seed.

    Returns:
        Series with the subset name (``train``/``val``/``test``) of every row.
    """
    rng = np.random.default_rng(seed)
    # Group label: positive if any image in the group is positive.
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
    parser = argparse.ArgumentParser(
        description="Build the deterministic, leakage-free train/val/test split. "
                    "Rewrites 1_data/splits/split_manifest.csv; the split is a pure "
                    "function of the catalogue and the configured seed, so re-running "
                    "it reproduces the same file.")
    parser.add_argument("--max-hamming", type=int, default=None,
                        help="near-duplicate threshold in bits (overrides the config)")
    args = parser.parse_args()

    logger = get_logger(__name__, log_file="6_results/logs/manifest_run.log")
    cfg = load_config()
    seed = cfg["seed"]
    raw_root = resolve(cfg["data"]["raw_root"])
    max_hamming = args.max_hamming or cfg["data"]["leakage"]["max_hamming"]

    catalog = pd.read_csv(resolve("1_data/splits/catalog.csv"), dtype={"zone": str, "year": str})
    logger.info("Catalogue: %d images, %.2f%% positive", len(catalog), 100 * catalog.label.mean())

    logger.info("Computing pHash for %d images...", len(catalog))
    hashes = compute_phashes(catalog.path.tolist(), raw_root)

    logger.info("Searching for near duplicates (Hamming <= %d)...", max_hamming)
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
    # A group with contradictory labels is evidence of label noise.
    conflict = catalog.groupby("dup_group").label.nunique()
    report["groups_with_conflicting_labels"] = int((conflict > 1).sum())

    catalog["split"] = grouped_stratified_split(
        catalog, "dup_group", "label", cfg["data"]["split"], seed
    )

    summary = (
        catalog.groupby("split")
        .agg(n=("label", "size"), positives=("label", "sum"), pos_rate=("label", "mean"),
             mean_score=("score", "mean"))
        .round(4)
    )
    report["split_summary"] = summary.to_dict(orient="index")
    report["split_by_year"] = catalog.pivot_table(index="split", columns="year", values="path", aggfunc="count").to_dict()

    # Sanity check: no duplicate group may be split across subsets.
    leaked = catalog.groupby("dup_group").split.nunique()
    report["groups_split_across_sets"] = int((leaked > 1).sum())
    assert report["groups_split_across_sets"] == 0, "Near-duplicate groups are split across subsets"

    out = resolve(cfg["data"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out, index=False)
    save_json(report, "6_results/logs/split_manifest_report.json")

    logger.info("Manifest written to %s", out)
    logger.info("\n%s", summary.to_string())
    for key in ("near_duplicate_pairs", "groups_with_more_than_one", "images_in_multi_groups",
                "largest_group", "groups_with_conflicting_labels", "groups_split_across_sets"):
        logger.info("  %s: %s", key, report[key])


if __name__ == "__main__":
    main()
