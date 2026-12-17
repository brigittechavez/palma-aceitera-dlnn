"""Patch sampling for the cross-domain study from the Global Oil Palm Layer 2019.

The reference labels come from Descals et al. (2021), *High-resolution global map of
smallholder and industrial closed-canopy oil palm plantations*, Earth System Science
Data 13(3), 1211-1231 (Zenodo 10.5281/zenodo.4473715, CC-BY-4.0). The map is a set of
100 x 100 km GeoTIFF tiles at 10 m with classes 1 = industrial oil palm,
2 = smallholder oil palm, 3 = other land cover (0 = no data).

Every tile is partitioned into non-overlapping square cells whose ground footprint
equals one WiDS tile (256 px x 3 m = 768 m). A cell is labelled ``oil_palm`` when the
mapped palm fraction is at least ``positive_min_fraction`` and ``no_oil_palm`` when it
contains no palm at all; cells in between are ambiguous and discarded, so the
reference labels are as clean as the map allows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

PALM_CLASSES = (1, 2)
NODATA_CLASS = 0
METERS_PER_DEGREE = 111_320.0


@dataclass(frozen=True)
class Region:
    """A geographic region of interest, given as a lon/lat bounding box."""

    name: str
    bbox: tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max

    def intersects(self, bounds: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = self.bbox
        return bounds[0] < x1 and bounds[2] > x0 and bounds[1] < y1 and bounds[3] > y0


def tiles_in_region(map_dir: str | Path, region: Region) -> list[Path]:
    """Return the map tiles that overlap ``region``."""
    tiles = []
    for path in sorted(Path(map_dir).glob("*.tif")):
        with rasterio.open(path) as src:
            if region.intersects(transform_bounds(src.crs, "EPSG:4326", *src.bounds)):
                tiles.append(path)
    return tiles


def cell_statistics(tile: Path, patch_m: float, region: Region) -> pd.DataFrame:
    """Compute palm and no-data fractions for every cell of one map tile.

    Args:
        tile: path of a GeoTIFF tile of the oil palm map (EPSG:4326).
        patch_m: ground size of a cell in metres.
        region: only cells whose centre falls inside the region are returned.

    Returns:
        One row per cell with its centre, lon/lat bounds, palm fraction and no-data fraction.
    """
    with rasterio.open(tile) as src:
        data = src.read(1)
        transform = src.transform
        res_deg = abs(transform.a)
        top_lat = transform.f
    # Cell size in pixels at the tile's mean latitude; the map is in geographic degrees,
    # so a fixed metric footprint needs a latitude correction on the x axis only.
    mean_lat = top_lat - data.shape[0] * res_deg / 2
    n_y = max(int(round(patch_m / (res_deg * METERS_PER_DEGREE))), 1)
    n_x = max(int(round(patch_m / (res_deg * METERS_PER_DEGREE * math.cos(math.radians(mean_lat))))), 1)
    rows, cols = data.shape[0] // n_y, data.shape[1] // n_x
    blocks = data[: rows * n_y, : cols * n_x].reshape(rows, n_y, cols, n_x)

    palm = np.isin(blocks, PALM_CLASSES).sum(axis=(1, 3))
    nodata = (blocks == NODATA_CLASS).sum(axis=(1, 3))
    total = n_y * n_x
    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")

    lon0 = transform.c + cc * n_x * res_deg
    lat0 = transform.f - rr * n_y * res_deg
    frame = pd.DataFrame({
        "tile": tile.stem,
        "row": rr.ravel(), "col": cc.ravel(),
        "lon_min": lon0.ravel(), "lon_max": (lon0 + n_x * res_deg).ravel(),
        "lat_max": lat0.ravel(), "lat_min": (lat0 - n_y * res_deg).ravel(),
        "palm_fraction": (palm / total).ravel(),
        "nodata_fraction": (nodata / total).ravel(),
    })
    frame["lon"] = (frame.lon_min + frame.lon_max) / 2
    frame["lat"] = (frame.lat_min + frame.lat_max) / 2
    x0, y0, x1, y1 = region.bbox
    inside = frame.lon.between(x0, x1) & frame.lat.between(y0, y1)
    return frame[inside & (frame.nodata_fraction == 0)].reset_index(drop=True)


def sample_cells(
    cells: pd.DataFrame,
    per_class: int,
    positive_min_fraction: float,
    negative_max_fraction: float,
    seed: int,
    oversample: float = 2.0,
) -> pd.DataFrame:
    """Draw a class-balanced candidate set, spread evenly over the map tiles.

    ``oversample`` candidates are drawn per requested patch because some will be
    rejected later for cloud cover. Positives and negatives come from the same tiles,
    so negatives share the landscape (forest, pasture, other crops) of the positives
    instead of being trivially easy.

    Returns:
        Candidates with a ``label`` column (1 = oil_palm, 0 = no_oil_palm) in random order.
    """
    rng = np.random.default_rng(seed)
    positives = cells[cells.palm_fraction >= positive_min_fraction].assign(label=1)
    negatives = cells[cells.palm_fraction <= negative_max_fraction].assign(label=0)
    negatives = negatives[negatives.tile.isin(positives.tile.unique())]

    def spread(frame: pd.DataFrame, n: int) -> pd.DataFrame:
        # Round-robin over tiles so that a single large plantation cannot dominate.
        groups = [g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))) for _, g in frame.groupby("tile")]
        picked, depth = [], 0
        while len(picked) < n and any(depth < len(g) for g in groups):
            for g in groups:
                if depth < len(g) and len(picked) < n:
                    picked.append(g.iloc[depth])
            depth += 1
        return pd.DataFrame(picked)

    n = int(per_class * oversample)
    sample = pd.concat([spread(positives, n), spread(negatives, n)], ignore_index=True)
    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
