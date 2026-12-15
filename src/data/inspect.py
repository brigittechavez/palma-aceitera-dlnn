"""Fase 1, paso 1: inspección del dataset crudo de WiDS 2019 y construcción del catálogo.

El dataset tal como lo sirve Kaggle hoy tiene los archivos renombrados: las imágenes se
llaman ``img_XXXXX.jpg`` mientras que los CSV de etiquetas usan los nombres originales
``img_XXXXX<AÑO>.jpg``. La carpeta ``leaderboard_holdout_data`` sí conserva los nombres
originales, así que se usa como piedra de Rosetta: se comparan hashes MD5 para deducir a
qué año corresponde cada carpeta, en vez de asumirlo.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from src.utils.common import get_logger, resolve, save_json

LOGGER = get_logger(__name__)

#: Carpetas de imágenes del dataset descomprimido.
IMAGE_DIRS = ("train_images", "leaderboard_test_data", "leaderboard_holdout_data")
#: CSV con etiquetas (image_id, has_oilpalm, score).
LABEL_FILES = ("traininglabels.csv", "testlabels.csv", "holdout.csv")


def md5(path: Path) -> str:
    """Hash MD5 del contenido del archivo."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(raw_root: Path) -> pd.DataFrame:
    """Lista todos los .jpg de las carpetas de imágenes con su hash y carpeta."""
    rows = []
    for folder in IMAGE_DIRS:
        directory = raw_root / folder
        if not directory.is_dir():
            LOGGER.warning("No existe la carpeta %s", directory)
            continue
        for file in sorted(directory.iterdir()):
            if file.suffix.lower() != ".jpg" or file.name.startswith("."):
                continue
            rows.append({"folder": folder, "file": file.name, "path": str(file.relative_to(raw_root)), "md5": md5(file)})
    df = pd.DataFrame(rows)
    LOGGER.info("Imágenes encontradas: %d (%s)", len(df), df.folder.value_counts().to_dict())
    return df


def load_labels(raw_root: Path) -> pd.DataFrame:
    """Concatena los CSV de etiquetas, anotando de cuál viene cada fila."""
    frames = []
    for name in LABEL_FILES:
        path = raw_root / name
        if not path.is_file():
            LOGGER.warning("No existe el CSV %s", path)
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame["label_source"] = name
        frames.append(frame)
    labels = pd.concat(frames, ignore_index=True)
    labels = labels.rename(columns={"image_id": "original_id", "has_oilpalm": "label"})
    LOGGER.info("Etiquetas: %d filas, %d ids únicos", len(labels), labels.original_id.nunique())
    return labels


def infer_year_per_folder(images: pd.DataFrame) -> dict[str, str]:
    """Deduce, por hash contra la carpeta holdout, qué año corresponde a cada carpeta.

    Devuelve un dict carpeta -> año ("2017"/"2018"). Lanza AssertionError si la evidencia
    es ambigua, para no asumir nada que luego contamine el split.
    """
    holdout = images[images.folder == "leaderboard_holdout_data"]
    by_hash = dict(zip(holdout.md5, holdout.file))
    mapping: dict[str, str] = {"leaderboard_holdout_data": "mixto"}

    for folder in ("train_images", "leaderboard_test_data"):
        subset = images[images.folder == folder]
        votes: dict[str, int] = defaultdict(int)
        matches = 0
        for file, digest in zip(subset.file, subset.md5):
            original = by_hash.get(digest)
            if original is None:
                continue
            stem_original, year = original[:-8], original[-8:-4]
            # El nombre corto debe ser el prefijo del original: img_00003.jpg -> img_000032017.jpg
            if stem_original + ".jpg" == file:
                votes[year] += 1
                matches += 1
        assert votes, f"Sin coincidencias de hash para {folder}: no se puede deducir el año"
        year, count = max(votes.items(), key=lambda kv: kv[1])
        purity = count / matches
        LOGGER.info("%s -> año %s (%d/%d coincidencias, pureza %.3f)", folder, year, count, matches, purity)
        assert purity == 1.0, f"Evidencia contradictoria para {folder}: {dict(votes)}"
        mapping[folder] = year
    return mapping


def build_catalog(raw_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construye el catálogo imagen<->etiqueta y un reporte de la inspección.

    El catálogo resultante tiene una fila por imagen física disponible y etiquetada,
    con las columnas: path, folder, file, md5, original_id, zone, year, label, score.
    """
    images = list_images(raw_root)
    labels = load_labels(raw_root)
    year_by_folder = infer_year_per_folder(images)

    def to_original_id(row: pd.Series) -> str:
        year = year_by_folder[row.folder]
        if year == "mixto":  # la carpeta holdout ya trae el nombre original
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

    # Duplicados exactos: la carpeta holdout repite imágenes de las otras dos.
    dup_groups = catalog.groupby("md5").size()
    report["exact_duplicate_groups"] = int((dup_groups > 1).sum())
    report["exact_duplicate_files"] = int((dup_groups[dup_groups > 1] - 1).sum())

    catalog = catalog[catalog.label.notna()].copy()
    # Al deduplicar se prefiere la carpeta holdout, cuyo nombre es el original verificado.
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

    # ¿Cuántas zonas tienen las dos tomas, y en cuántas cambia la etiqueta?
    pivot = catalog.pivot_table(index="zone", columns="year", values="label", aggfunc="first")
    if {"2017", "2018"}.issubset(pivot.columns):
        both = pivot.dropna(subset=["2017", "2018"])
        changed = both[both["2017"] != both["2018"]]
        report["zones_with_both_years"] = int(len(both))
        report["zones_label_changed"] = int(len(changed))
        report["zones_label_changed_rate"] = round(len(changed) / max(len(both), 1), 4)
        report["zones_0_to_1"] = int(((both["2017"] == 0) & (both["2018"] == 1)).sum())
        report["zones_1_to_0"] = int(((both["2017"] == 1) & (both["2018"] == 0)).sum())

    sizes = {}
    for path in catalog.path.sample(min(300, len(catalog)), random_state=0):
        with Image.open(raw_root / path) as im:
            sizes[f"{im.size[0]}x{im.size[1]}_{im.mode}"] = sizes.get(f"{im.size[0]}x{im.size[1]}_{im.mode}", 0) + 1
    report["image_sizes_sample"] = sizes

    return catalog.reset_index(drop=True), report


def verify_zone_hypothesis(catalog: pd.DataFrame, raw_root: Path, n: int = 400, seed: int = 0) -> dict[str, Any]:
    """Comprueba empíricamente que el número de zona identifica el mismo lugar en 2017 y 2018.

    Compara la distancia pHash entre pares de la misma zona (2017 vs 2018) contra pares
    de zonas distintas. Si la hipótesis es correcta, los pares de la misma zona deben
    ser claramente más parecidos.
    """
    import imagehash

    pivot = catalog.pivot_table(index="zone", columns="year", values="path", aggfunc="first")
    if not {"2017", "2018"}.issubset(pivot.columns):
        return {"status": "sin pares de años"}
    both = pivot.dropna(subset=["2017", "2018"]).sample(min(n, len(pivot.dropna(subset=["2017", "2018"]))), random_state=seed)

    def phash(rel: str) -> Any:
        with Image.open(raw_root / rel) as im:
            return imagehash.phash(im.convert("RGB"))

    same = [phash(a) - phash(b) for a, b in zip(both["2017"], both["2018"])]
    shuffled = both["2018"].sample(frac=1.0, random_state=seed + 1).tolist()
    diff = [phash(a) - phash(b) for a, b in zip(both["2017"], shuffled)]
    out = {
        "pairs_compared": len(same),
        "same_zone_mean_hamming": round(float(pd.Series(same).mean()), 2),
        "same_zone_median_hamming": float(pd.Series(same).median()),
        "different_zone_mean_hamming": round(float(pd.Series(diff).mean()), 2),
        "same_zone_le_10_rate": round(float((pd.Series(same) <= 10).mean()), 4),
        "different_zone_le_10_rate": round(float((pd.Series(diff) <= 10).mean()), 4),
    }
    out["hypothesis_supported"] = bool(out["same_zone_mean_hamming"] < out["different_zone_mean_hamming"] - 3)
    return out


def main() -> None:
    from src.utils.common import load_config

    cfg = load_config()
    raw_root = resolve(cfg["data"]["raw_root"])
    catalog, report = build_catalog(raw_root)
    report["zone_hypothesis"] = verify_zone_hypothesis(catalog, raw_root)

    out_csv = resolve("data/splits/catalog.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out_csv, index=False)
    save_json(report, "artifacts/logs/inspeccion_dataset.json")

    LOGGER.info("Catálogo guardado en %s (%d filas)", out_csv, len(catalog))
    for key, value in report.items():
        LOGGER.info("  %s: %s", key, value)


if __name__ == "__main__":
    main()
