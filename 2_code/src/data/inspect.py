"""Inspection of the raw WiDS 2019 dataset and construction of the image catalogue.

In the dataset as currently distributed by Kaggle the image files have been renamed:
images are called ``img_XXXXX.jpg`` while the label CSVs use the original names
``img_XXXXX<YEAR>.jpg``. The ``leaderboard_holdout_data`` folder keeps the original
names, so it serves as a Rosetta stone: MD5 hashes are compared to infer which year
each folder corresponds to, instead of assuming it.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.common import get_logger, resolve, save_json, under

LOGGER = get_logger(__name__)

#: Image folders of the extracted dataset.
IMAGE_DIRS = ("train_images", "leaderboard_test_data", "leaderboard_holdout_data")
#: Label CSVs (image_id, has_oilpalm, score).
LABEL_FILES = ("traininglabels.csv", "testlabels.csv", "holdout.csv")
#: Year tag of the holdout folder, which mixes both acquisition years.
MIXED_YEAR = "mixed"


def md5(path: Path) -> str:
    """Return the MD5 digest of a file's content."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(raw_root: Path) -> pd.DataFrame:
    """List every ``.jpg`` in the image folders together with its folder and MD5 hash.

    Args:
        raw_root: root of the extracted dataset.

    Returns:
        DataFrame with columns ``folder``, ``file``, ``path`` and ``md5``.
    """
    rows = []
    for folder in IMAGE_DIRS:
        directory = raw_root / folder
        if not directory.is_dir():
            LOGGER.warning("Folder not found: %s", directory)
            continue
        for file in sorted(directory.iterdir()):
            if file.suffix.lower() != ".jpg" or file.name.startswith("."):
                continue
            rows.append({"folder": folder, "file": file.name, "path": file.relative_to(raw_root).as_posix(), "md5": md5(file)})
    df = pd.DataFrame(rows)
    LOGGER.info("Images found: %d (%s)", len(df), df.folder.value_counts().to_dict())
    return df


def load_labels(raw_root: Path) -> pd.DataFrame:
    """Concatenate the label CSVs, recording the source file of every row.

    Args:
        raw_root: root of the extracted dataset.

    Returns:
        DataFrame with columns ``original_id``, ``label``, ``score`` and ``label_source``.
    """
    frames = []
    for name in LABEL_FILES:
        path = raw_root / name
        if not path.is_file():
            LOGGER.warning("Label file not found: %s", path)
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame["label_source"] = name
        frames.append(frame)
    labels = pd.concat(frames, ignore_index=True)
    labels = labels.rename(columns={"image_id": "original_id", "has_oilpalm": "label"})
    LOGGER.info("Labels: %d rows, %d unique ids", len(labels), labels.original_id.nunique())
    return labels


def infer_year_per_folder(images: pd.DataFrame) -> dict[str, str]:
    """Infer the acquisition year of each folder by hash matching against the holdout folder.

    Args:
        images: output of :func:`list_images`.

    Returns:
        Mapping folder -> year (``"2017"``/``"2018"``; ``"mixed"`` for the holdout folder).

    Raises:
        AssertionError: if the evidence is missing or contradictory, so that no
            unverified assumption propagates into the split.
    """
    holdout = images[images.folder == "leaderboard_holdout_data"]
    by_hash = dict(zip(holdout.md5, holdout.file))
    mapping: dict[str, str] = {"leaderboard_holdout_data": MIXED_YEAR}

    for folder in ("train_images", "leaderboard_test_data"):
        subset = images[images.folder == folder]
        votes: dict[str, int] = defaultdict(int)
        matches = 0
        for file, digest in zip(subset.file, subset.md5):
            original = by_hash.get(digest)
            if original is None:
                continue
            stem_original, year = original[:-8], original[-8:-4]
            # The short name must be the prefix of the original: img_00003.jpg -> img_000032017.jpg
            if stem_original + ".jpg" == file:
                votes[year] += 1
                matches += 1
        assert votes, f"No hash matches for {folder}: the year cannot be inferred"
        year, count = max(votes.items(), key=lambda kv: kv[1])
        purity = count / matches
        LOGGER.info("%s -> year %s (%d/%d matches, purity %.3f)", folder, year, count, matches, purity)
        assert purity == 1.0, f"Contradictory evidence for {folder}: {dict(votes)}"
        mapping[folder] = year
    return mapping


def build_catalog(raw_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the image-label catalogue and an inspection report.

    Args:
        raw_root: root of the extracted dataset.

    Returns:
        ``(catalog, report)``. The catalogue has one row per available, labelled and
        unique physical image, with columns: path, folder, file, md5, original_id,
        zone, year, label, score.
    """
    images = list_images(raw_root)
    labels = load_labels(raw_root)
    year_by_folder = infer_year_per_folder(images)

    def to_original_id(row: pd.Series) -> str:
        year = year_by_folder[row.folder]
        if year == MIXED_YEAR:  # the holdout folder already carries the original name
            return row.file
        return f"{row.file[:-4]}{year}.jpg"

    images["original_id"] = images.apply(to_original_id, axis=1)
    catalog = images.merge(labels, on="original_id", how="left")

    report: dict[str, Any] = {
        "year_by_folder": year_by_folder,
        "images_found": int(len(images)),
        "images_per_folder": images.folder.value_counts().to_dict(),
        "label_rows": int(len(labels)),
        "unique_label_ids": int(labels.original_id.nunique()),
        "matched": int(catalog.label.notna().sum()),
        "unmatched_images": int(catalog.label.isna().sum()),
    }

    # Exact duplicates: the holdout folder repeats images from the other two folders.
    dup_groups = catalog.groupby("md5").size()
    report["exact_duplicate_groups"] = int((dup_groups > 1).sum())
    report["exact_duplicate_files"] = int((dup_groups[dup_groups > 1] - 1).sum())

    catalog = catalog[catalog.label.notna()].copy()
    # When deduplicating, prefer the holdout copy, whose file name is the verified original.
    priority = {"leaderboard_holdout_data": 0, "train_images": 1, "leaderboard_test_data": 2}
    catalog["_prio"] = catalog.folder.map(priority)
    catalog = catalog.sort_values(["md5", "_prio"]).drop_duplicates("md5", keep="first").drop(columns="_prio")

    catalog["zone"] = catalog.original_id.str[4:-8]
    catalog["year"] = catalog.original_id.str[-8:-4]
    catalog["label"] = catalog.label.astype(int)

    report["unique_labeled_images"] = int(len(catalog))
    report["positive_rate"] = round(float(catalog.label.mean()), 4)
    report["unique_zones"] = int(catalog.zone.nunique())
    report["images_per_year"] = catalog.year.value_counts().to_dict()
    report["score_lt_1_rate"] = round(float((catalog.score < 1).mean()), 4)
    report["score_describe"] = {k: round(float(v), 4) for k, v in catalog.score.describe().items()}

    # How many zones have both acquisitions, and how often does the label change?
    pivot = catalog.pivot_table(index="zone", columns="year", values="label", aggfunc="first")
    if {"2017", "2018"}.issubset(pivot.columns):
        both = pivot.dropna(subset=["2017", "2018"])
        changed = both[both["2017"] != both["2018"]]
        report["zones_with_both_years"] = int(len(both))
        report["zones_label_changed"] = int(len(changed))
        report["zones_label_changed_rate"] = round(len(changed) / max(len(both), 1), 4)
        report["zones_0_to_1"] = int(((both["2017"] == 0) & (both["2018"] == 1)).sum())
        report["zones_1_to_0"] = int(((both["2017"] == 1) & (both["2018"] == 0)).sum())

    sizes: dict[str, int] = {}
    for path in catalog.path.sample(min(300, len(catalog)), random_state=0):
        with Image.open(under(raw_root, path)) as im:
            key = f"{im.size[0]}x{im.size[1]}_{im.mode}"
            sizes[key] = sizes.get(key, 0) + 1
    report["image_sizes_sample"] = sizes

    return catalog.reset_index(drop=True), report


def verify_zone_hypothesis(catalog: pd.DataFrame, raw_root: Path, n: int = 400, seed: int = 0) -> dict[str, Any]:
    """Test empirically whether the zone number identifies the same location in 2017 and 2018.

    Compares same-zone pairs (2017 vs 2018) with pairs drawn from different zones, under
    two independent measures: perceptual-hash distance, which is robust to brightness and
    contrast changes, and the Pearson correlation of the raw greyscale pixels, which is
    not. If the hypothesis held, same-zone pairs would be clearly more similar under both.

    Args:
        catalog: output of :func:`build_catalog`.
        raw_root: root of the extracted dataset.
        n: maximum number of zone pairs compared.
        seed: random seed for the sampling.

    Returns:
        Summary statistics and the boolean ``hypothesis_supported``.
    """
    import imagehash

    pivot = catalog.pivot_table(index="zone", columns="year", values="path", aggfunc="first")
    if not {"2017", "2018"}.issubset(pivot.columns):
        return {"status": "no_year_pairs"}
    paired = pivot.dropna(subset=["2017", "2018"])
    both = paired.sample(min(n, len(paired)), random_state=seed)

    def phash(rel: str) -> Any:
        with Image.open(raw_root / rel) as im:
            return imagehash.phash(im.convert("RGB"))

    def pixels(rel: str) -> np.ndarray:
        """Flattened greyscale pixels, as a float vector."""
        with Image.open(raw_root / rel) as im:
            return np.asarray(im.convert("L"), dtype=np.float64).ravel()

    def correlation(a: str, b: str) -> float:
        """Pearson correlation between two tiles, 0.0 when one of them is flat."""
        x, y = pixels(a), pixels(b)
        if x.std() == 0 or y.std() == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    same = [phash(a) - phash(b) for a, b in zip(both["2017"], both["2018"])]
    shuffled = both["2018"].sample(frac=1.0, random_state=seed + 1).tolist()
    diff = [phash(a) - phash(b) for a, b in zip(both["2017"], shuffled)]
    same_corr = [correlation(a, b) for a, b in zip(both["2017"], both["2018"])]
    diff_corr = [correlation(a, b) for a, b in zip(both["2017"], shuffled)]
    out = {
        "pairs_compared": len(same),
        "same_zone_mean_hamming": round(float(pd.Series(same).mean()), 2),
        "same_zone_median_hamming": float(pd.Series(same).median()),
        "different_zone_mean_hamming": round(float(pd.Series(diff).mean()), 2),
        "same_zone_le_10_rate": round(float((pd.Series(same) <= 10).mean()), 4),
        "different_zone_le_10_rate": round(float((pd.Series(diff) <= 10).mean()), 4),
        "same_zone_mean_pixel_corr": round(float(pd.Series(same_corr).mean()), 4),
        "different_zone_mean_pixel_corr": round(float(pd.Series(diff_corr).mean()), 4),
    }
    out["hypothesis_supported"] = bool(out["same_zone_mean_hamming"] < out["different_zone_mean_hamming"] - 3)
    return out


def main() -> None:
    from src.utils.common import load_config

    logger = get_logger(__name__, log_file="6_results/logs/inspection_run.log")
    cfg = load_config()
    raw_root = resolve(cfg["data"]["raw_root"])
    catalog, report = build_catalog(raw_root)
    report["zone_hypothesis"] = verify_zone_hypothesis(catalog, raw_root)

    out_csv = resolve("1_data/splits/catalog.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out_csv, index=False)
    save_json(report, "6_results/logs/dataset_inspection.json")

    logger.info("Catalogue written to %s (%d rows)", out_csv, len(catalog))
    for key, value in report.items():
        logger.info("  %s: %s", key, value)


if __name__ == "__main__":
    main()
