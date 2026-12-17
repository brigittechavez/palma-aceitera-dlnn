"""Sentinel-2 L2A patch retrieval from the public Earth Search STAC catalogue.

A single acquisition over the humid tropics is rarely clean: thin clouds and haze are
frequent and are often missed by the scene classification layer (SCL). Each patch is
therefore a **per-pixel median composite** of several acquisitions, the standard
remote-sensing technique for cloud-free mosaics (the Global Oil Palm Layer itself was
produced from half-year composites):

1. acquisitions covering the patch are tried from the clearest scene downwards;
2. an acquisition is used if its SCL marks at most ``max_patch_cloud`` of the patch as
   cloud, shadow, cirrus, saturated or no-data; those pixels are masked;
3. the true-colour (TCI, 10 m, 8-bit) values of the remaining pixels are combined with
   a per-pixel median over ``composite_size`` acquisitions; transient clouds and haze
   are outliers in time and are removed by the median;
4. patches dominated by open water are rejected, because the WiDS tiles are land scenes,
   and so are composites that still contain cloud-like pixels (bright and unsaturated).

The composite is resampled to the 256 x 256 input size of the model. Only windowed
reads of Cloud-Optimised GeoTIFFs are performed (a few HTTP range requests per patch).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import rasterio
from PIL import Image
from pystac_client import Client
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

# Anonymous access to the public sentinel-cogs bucket; skip directory listings on open.
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "1")

#: SCL classes treated as unusable: 0 no data, 1 saturated, 3 cloud shadow,
#: 8 cloud (medium probability), 9 cloud (high probability), 10 thin cirrus.
INVALID_SCL = (0, 1, 3, 8, 9, 10)
#: SCL class 6: water.
WATER_SCL = 6


@dataclass
class PatchResult:
    """A retrieved composite patch and the provenance of the acquisitions it came from."""

    image: np.ndarray        # (256, 256, 3) uint8
    item_ids: list[str]
    dates: list[str]
    water_fraction: float


def _read_window(href: str, bounds_lonlat: tuple[float, float, float, float]) -> np.ndarray:
    """Read the pixels of ``href`` covering a lon/lat box, in the raster's own CRS."""
    with rasterio.open(href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bounds_lonlat)
        window = from_bounds(*bounds, transform=src.transform)
        return src.read(window=window, boundless=True, fill_value=0)


def cloud_like_fraction(rgb: np.ndarray, min_brightness: float = 110.0, max_chroma: float = 25.0) -> float:
    """Fraction of bright, unsaturated pixels (the spectral signature of cloud in TCI).

    Bare soil, sand and roads are bright as well but strongly coloured (large max - min
    over the channels), so they are not counted.
    """
    rgb = rgb.astype(np.float32)
    lo, hi = rgb.min(axis=2), rgb.max(axis=2)
    return float(((lo > min_brightness) & (hi - lo < max_chroma)).mean())


def _resize_nearest(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resample a 20 m SCL window to the 10 m TCI grid without mixing class codes."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((shape[1], shape[0]), Image.NEAREST))


class Sentinel2Fetcher:
    """Build cloud-free Sentinel-2 true-colour composites for lon/lat boxes.

    Args:
        stac_url: STAC API endpoint.
        collection: STAC collection id.
        date_range: ``"YYYY-MM-DD/YYYY-MM-DD"``.
        max_scene_cloud: scene-level cloud cover filter, in percent.
        max_patch_cloud: maximum invalid SCL fraction for an acquisition to be used.
        composite_size: acquisitions combined in the median.
        min_acquisitions: fewer usable acquisitions than this -> the patch is rejected.
        max_water_fraction: patches with more open water (SCL class 6) are rejected.
        max_residual_cloud: composites with more cloud-like pixels are rejected.
        max_attempts: acquisitions inspected per patch.
        size: output side in pixels.
    """

    def __init__(self, stac_url: str, collection: str, date_range: str, max_scene_cloud: float,
                 max_patch_cloud: float, composite_size: int = 5, min_acquisitions: int = 3,
                 max_water_fraction: float = 0.3, max_residual_cloud: float = 0.02,
                 max_attempts: int = 20, size: int = 256) -> None:
        self.client = Client.open(stac_url)
        self.collection = collection
        self.date_range = date_range
        self.max_scene_cloud = max_scene_cloud
        self.max_patch_cloud = max_patch_cloud
        self.composite_size = composite_size
        self.min_acquisitions = min_acquisitions
        self.max_water_fraction = max_water_fraction
        self.max_residual_cloud = max_residual_cloud
        self.max_attempts = max_attempts
        self.size = size

    def candidates(self, bounds: tuple[float, float, float, float]) -> list:
        """Acquisitions covering ``bounds``, clearest scene first."""
        search = self.client.search(
            collections=[self.collection], bbox=list(bounds), datetime=self.date_range,
            query={"eo:cloud_cover": {"lt": self.max_scene_cloud}}, max_items=200,
        )
        return sorted(search.items(), key=lambda it: it.properties.get("eo:cloud_cover", 100.0))

    def fetch(self, bounds: tuple[float, float, float, float]) -> PatchResult | None:
        """Return the median composite of the patch, or ``None`` if it cannot be built."""
        stack, water, used, dates, shape = [], [], [], [], None
        for item in self.candidates(bounds)[: self.max_attempts]:
            try:
                scl = _read_window(item.assets["scl"].href, bounds)[0]
                if scl.size == 0 or np.isin(scl, INVALID_SCL).mean() > self.max_patch_cloud:
                    continue
                rgb = np.transpose(_read_window(item.assets["visual"].href, bounds)[:3], (1, 2, 0))
            except (rasterio.errors.RasterioIOError, KeyError):
                continue
            if rgb.size == 0:
                continue
            if shape is None:
                shape = rgb.shape[:2]
            if rgb.shape[:2] != shape:  # a different UTM zone gives a slightly different grid
                rgb = np.asarray(Image.fromarray(rgb).resize((shape[1], shape[0]), Image.BILINEAR))
            scl10 = _resize_nearest(scl, shape)
            invalid = np.isin(scl10, INVALID_SCL) | (rgb.max(axis=2) == 0)
            layer = rgb.astype(np.float32)
            layer[invalid] = np.nan
            stack.append(layer)
            water.append(float((scl10 == WATER_SCL).mean()))
            used.append(item.id)
            dates.append(item.properties["datetime"][:10])
            if len(stack) >= self.composite_size:
                break
        if len(stack) < self.min_acquisitions or float(np.median(water)) > self.max_water_fraction:
            return None
        with np.errstate(all="ignore"):
            composite = np.nanmedian(np.stack(stack), axis=0)
        if np.isnan(composite).mean() > 0.01:
            return None
        composite = np.nan_to_num(composite, nan=float(np.nanmedian(composite)))
        if cloud_like_fraction(composite) > self.max_residual_cloud:
            return None
        image = Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8))
        image = np.asarray(image.resize((self.size, self.size), Image.BICUBIC))
        return PatchResult(image, used, dates, float(np.median(water)))
