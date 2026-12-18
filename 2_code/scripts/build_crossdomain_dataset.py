"""Build the labelled Sentinel-2 evaluation sets for the cross-domain study.

For every region in ``crossdomain.regions`` (Peruvian Amazon and a Borneo control):

1. download the Global Oil Palm Layer 2019 once (Descals et al., 2021);
2. partition the overlapping map tiles into 768 m cells and keep the unambiguous ones;
3. build a cloud-free Sentinel-2 median composite for each candidate cell;
4. stop when ``patches_per_class`` patches of each class have been collected.

Output: ``1_data/crossdomain/<region>/images/*.png`` and ``.../manifest.csv`` with the
label, palm fraction, coordinates and acquisition provenance of every patch.

Usage:
    python -m scripts.build_crossdomain_dataset
    python -m scripts.build_crossdomain_dataset --region peru_amazon --workers 12
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image

from src.crossdomain.sampling import Region, cell_statistics, sample_cells, tiles_in_region
from src.crossdomain.sentinel import Sentinel2Fetcher
from src.utils.common import ensure_dir, get_logger, load_config, read_json, resolve, save_json

LOGGER = get_logger(__name__, log_file="6_results/logs/crossdomain_build_run.log")


def download_oil_palm_map(cfg: dict) -> None:
    """Download and extract the oil palm map tiles if they are not present yet."""
    root = ensure_dir(cfg["root"])
    map_dir = root / "map"
    if map_dir.exists() and any(map_dir.glob("*.tif")):
        return
    archive = root / "oil_palm_map_2019.zip"
    LOGGER.info("Downloading the Global Oil Palm Layer 2019 (~97 MB) ...")
    urllib.request.urlretrieve(cfg["oil_palm_map_url"], archive)
    with zipfile.ZipFile(archive) as outer:
        outer.extractall(root / "_tmp")
    with zipfile.ZipFile(root / "_tmp" / "oil_palm_map.zip") as inner:
        inner.extractall(map_dir)
    shutil.rmtree(root / "_tmp")
    archive.unlink()
    LOGGER.info("Map tiles extracted to %s", map_dir)


def build_region(name: str, region_cfg: dict, cfg: dict, seed: int, workers: int) -> pd.DataFrame:
    """Sample cells, retrieve their Sentinel-2 patches and write the region manifest."""
    region = Region(name, tuple(region_cfg["bbox"]))
    out_dir = ensure_dir(f"{cfg['root']}/{name}/images")
    tiles = tiles_in_region(resolve(cfg["root"]) / "map", region)
    LOGGER.info("[%s] %d map tiles overlap the region", name, len(tiles))

    cells = pd.concat([cell_statistics(t, cfg["patch_m"], region) for t in tiles], ignore_index=True)
    LOGGER.info("[%s] %d valid cells | >=%.0f%% palm: %d | no palm: %d", name, len(cells),
                100 * cfg["positive_min_fraction"],
                (cells.palm_fraction >= cfg["positive_min_fraction"]).sum(),
                (cells.palm_fraction <= cfg["negative_max_fraction"]).sum())

    per_class = int(cfg["patches_per_class"])
    candidates = sample_cells(cells, per_class, cfg["positive_min_fraction"],
                              cfg["negative_max_fraction"], seed, oversample=3.0)
    fetcher = Sentinel2Fetcher(cfg["stac_url"], cfg["collection"], cfg["date_range"],
                               cfg["max_scene_cloud"], cfg["max_patch_cloud"], cfg["composite_size"],
                               cfg["min_acquisitions"], cfg["max_water_fraction"],
                               cfg["max_residual_cloud"])

    def job(idx: int, row: pd.Series) -> dict | None:
        result = fetcher.fetch((row.lon_min, row.lat_min, row.lon_max, row.lat_max))
        if result is None:
            return None
        file_name = f"{name}_{idx:05d}.png"
        Image.fromarray(result.image).save(out_dir / file_name)
        return {
            "path": f"{name}/images/{file_name}", "label": int(row.label),
            "palm_fraction": round(float(row.palm_fraction), 4), "map_tile": row.tile,
            "lon": round(float(row.lon), 5), "lat": round(float(row.lat), 5),
            "n_acquisitions": len(result.item_ids), "s2_items": ";".join(result.item_ids),
            "dates": ";".join(result.dates), "water_fraction": round(result.water_fraction, 4),
        }

    records: list[dict] = []
    counts = {0: 0, 1: 0}
    # Candidates are processed in chunks so that collection stops once both classes are full.
    chunk = workers * 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(candidates), chunk):
            todo = [(i, r) for i, r in candidates.iloc[start:start + chunk].iterrows() if counts[int(r.label)] < per_class]
            if not todo:
                break
            futures = [pool.submit(job, i, r) for i, r in todo]
            for future in as_completed(futures):
                record = future.result()
                if record and counts[record["label"]] < per_class:
                    counts[record["label"]] += 1
                    records.append(record)
            LOGGER.info("[%s] %d/%d candidates processed | oil_palm %d | no_oil_palm %d",
                        name, min(start + chunk, len(candidates)), len(candidates), counts[1], counts[0])
            if min(counts.values()) >= per_class:
                break

    manifest = pd.DataFrame(records).sort_values("path").reset_index(drop=True)
    kept = set(manifest.path.str.split("/").str[-1])
    for png in out_dir.glob("*.png"):  # surplus patches fetched after a class was full
        if png.name not in kept:
            png.unlink()
    manifest.to_csv(resolve(f"{cfg['root']}/{name}/manifest.csv"), index=False)
    LOGGER.info("[%s] manifest written: %d patches (%s)", name, len(manifest),
                manifest.label.value_counts().to_dict())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Sentinel-2 cross-domain evaluation sets")
    parser.add_argument("--region", default=None, help="build only this region")
    parser.add_argument("--workers", type=int, default=8, help="concurrent HTTP workers")
    args = parser.parse_args()

    cfg = load_config()
    cd_cfg = cfg["crossdomain"]
    download_oil_palm_map(cd_cfg)
    summary = read_json("6_results/logs/crossdomain_dataset.json") or {}
    for name, region_cfg in cd_cfg["regions"].items():
        if args.region and name != args.region:
            continue
        manifest = build_region(name, region_cfg, cd_cfg, cfg["seed"], args.workers)
        summary[name] = {
            "description": region_cfg["description"], "patches": len(manifest),
            "class_counts": {str(k): int(v) for k, v in manifest.label.value_counts().items()},
            "map_tiles": int(manifest.map_tile.nunique()),
            "acquisitions_per_patch_mean": round(float(manifest.n_acquisitions.mean()), 2),
            "acquisition_dates": [min(d for ds in manifest.dates for d in ds.split(";")),
                                  max(d for ds in manifest.dates for d in ds.split(";"))],
        }
    save_json(summary, "6_results/logs/crossdomain_dataset.json")


if __name__ == "__main__":
    main()
