"""Authentic satellite and glacier inventory discovery and windowed acquisition.

Sources:
    - Sentinel-2 Level-2A COGs: AWS Earth Search STAC v1
    - Landsat 8/9 Collection 2 Level-2 COGs: Microsoft Planetary Computer STAC v1
    - Glacier Inventory: Randolph Glacier Inventory (RGI) 6.0 via GLIMS OGC WFS
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject


def build_common_utm_grid(
    bbox_wgs84: Tuple[float, float, float, float],
    dst_crs: str = "EPSG:32644",
    resolution_m: float = 30.0,
) -> Dict[str, Any]:
    """Create a deterministic 30 m UTM grid specification covering the study bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    transformer = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    xs, ys = [], []
    for lon in (min_lon, max_lon):
        for lat in (min_lat, max_lat):
            x, y = transformer.transform(lon, lat)
            xs.append(x)
            ys.append(y)

    # Snap bounds cleanly to 30m multiples
    min_x = float(np.floor(min(xs) / resolution_m) * resolution_m)
    max_x = float(np.ceil(max(xs) / resolution_m) * resolution_m)
    min_y = float(np.floor(min(ys) / resolution_m) * resolution_m)
    max_y = float(np.ceil(max(ys) / resolution_m) * resolution_m)

    width = int(round((max_x - min_x) / resolution_m))
    height = int(round((max_y - min_y) / resolution_m))
    transform = from_origin(min_x, max_y, resolution_m, resolution_m)

    return {
        "crs": dst_crs,
        "resolution_m": resolution_m,
        "bounds_utm": [min_x, min_y, max_x, max_y],
        "bounds_wgs84": list(bbox_wgs84),
        "width": width,
        "height": height,
        "transform": transform,
    }


def download_rgi_gangotri_basin(
    wfs_url: str,
    layer: str,
    bbox_wgs84: Tuple[float, float, float, float],
    out_geojson: str | Path,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Download authentic RGI 6.0 glacier outlines covering the study area via GLIMS WFS."""
    out_geojson = Path(out_geojson)
    out_geojson.parent.mkdir(parents=True, exist_ok=True)

    # Pad query bbox slightly so boundary glaciers are completely captured
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    cql = (
        f"CENLON>={min_lon - 0.10} AND CENLON<={max_lon + 0.10} "
        f"AND CENLAT>={min_lat - 0.10} AND CENLAT<={max_lat + 0.10}"
    )
    params = {
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetFeature",
        "typeName": layer,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "CQL_FILTER": cql,
    }
    full_url = f"{wfs_url}?{urllib.parse.urlencode(params)}"

    if not out_geojson.exists():
        req = urllib.request.Request(full_url, headers={"User-Agent": "GlacierSegmentationResearch/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw_bytes = resp.read()
        data = json.loads(raw_bytes.decode("utf-8"))
        if not data.get("features"):
            raise RuntimeError(f"GLIMS WFS returned 0 features for query: {full_url}")
        with open(out_geojson, "w", encoding="utf-8") as f:
            json.dump(data, f)

    gdf = gpd.read_file(out_geojson)
    prov = {
        "provider": "GLIMS / Randolph Glacier Inventory (RGI 6.0)",
        "source_url": full_url,
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "num_glaciers": int(len(gdf)),
        "total_area_km2": float(gdf["AREA"].sum()) if "AREA" in gdf.columns else None,
        "primary_glacier_present": bool((gdf.get("RGIID", "") == "RGI60-15.06881").any()),
    }
    return gdf, prov


def discover_sentinel2_items(
    stac_url: str,
    collection: str,
    scene_ids: List[str],
) -> Dict[str, Any]:
    """Fetch and verify specific Sentinel-2 L2A STAC items from AWS Earth Search."""
    client = pystac_client.Client.open(stac_url)
    search = client.search(collections=[collection], ids=scene_ids)
    items = {item.id: item for item in search.items()}
    missing = [sid for sid in scene_ids if sid not in items]
    if missing:
        raise RuntimeError(f"Missing Sentinel-2 scenes from {stac_url}: {missing}")
    return items


def discover_landsat_items(
    stac_url: str,
    collection: str,
    scene_ids: List[str],
) -> Dict[str, Any]:
    """Fetch and sign Landsat Collection 2 Level-2 STAC items from Planetary Computer."""
    client = pystac_client.Client.open(stac_url, modifier=planetary_computer.sign_inplace)
    search = client.search(collections=[collection], ids=scene_ids)
    items = {item.id: item for item in search.items()}
    missing = [sid for sid in scene_ids if sid not in items]
    if missing:
        raise RuntimeError(f"Missing Landsat scenes from {stac_url}: {missing}")
    return items


def _read_and_reproject_asset(
    href: str,
    grid: Dict[str, Any],
    resampling: Resampling,
    dst_dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, Optional[float]]:
    """Read a remote COG and reproject directly onto the target 30 m UTM grid."""
    dst = np.zeros((grid["height"], grid["width"]), dtype=dst_dtype)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    ):
        with rasterio.open(href) as src:
            src_nodata = src.nodata
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src_nodata,
                dst_transform=grid["transform"],
                dst_crs=grid["crs"],
                dst_nodata=0,
                resampling=resampling,
            )
    return dst, src_nodata


def _s2_scale_and_offset(item: Any, asset_key: str, raw_arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Convert Sentinel-2 L2A DN values to surface reflectance using metadata + empirical verification."""
    asset = item.assets[asset_key]
    rb = asset.extra_fields.get("raster:bands", [{}])[0]
    scale = float(rb.get("scale", 0.0001))
    meta_offset = rb.get("offset", 0.0)
    boa_applied = item.properties.get("earthsearch:boa_offset_applied")
    baseline = str(item.properties.get("s2:processing_baseline", "0.0"))

    valid = raw_arr > 0
    p01 = float(np.percentile(raw_arr[valid], 1)) if np.any(valid) else 0.0

    # In ESA PB >= 04.00, +1000 DN offset raises dark pixels above ~1000.
    # Earth Search v1 sets earthsearch:boa_offset_applied=True when it includes offset=-0.1 in raster:bands.
    if meta_offset is not None and float(meta_offset) < 0 and p01 >= 900:
        eff_offset = float(meta_offset)
    elif boa_applied is False and float(baseline) >= 4.0 and p01 >= 900:
        eff_offset = -0.1
    else:
        eff_offset = 0.0

    refl = raw_arr.astype(np.float32) * scale + eff_offset
    refl[~valid] = np.nan
    refl = np.clip(refl, 0.0, 1.0)
    return refl, scale, eff_offset


def download_sentinel2_scene_window(
    item: Any,
    grid: Dict[str, Any],
    out_tif: str | Path,
) -> Dict[str, Any]:
    """Stream required Sentinel-2 bands via COG range requests, harmonize to 30m UTM, and save GeoTIFF."""
    out_tif = Path(out_tif)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    meta_json = out_tif.with_suffix(".json")

    if out_tif.exists() and meta_json.exists():
        with open(meta_json, "r", encoding="utf-8") as f:
            return json.load(f)

    band_keys = ["blue", "green", "red", "nir", "swir16", "swir22"]
    stack = np.zeros((7, grid["height"], grid["width"]), dtype=np.float32)
    scaling_log: Dict[str, Any] = {}

    for idx, key in enumerate(band_keys):
        href = item.assets[key].href
        raw_dn, src_nodata = _read_and_reproject_asset(
            href, grid, resampling=Resampling.bilinear, dst_dtype=np.float32
        )
        refl, scale, offset = _s2_scale_and_offset(item, key, raw_dn)
        stack[idx] = refl
        scaling_log[key] = {"scale": scale, "offset": offset, "src_nodata": src_nodata}

    scl_arr, _ = _read_and_reproject_asset(
        item.assets["scl"].href, grid, resampling=Resampling.nearest, dst_dtype=np.float32
    )
    stack[6] = scl_arr

    profile = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": 7,
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "compress": "deflate",
        "tiled": True,
        "nodata": np.nan,
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(stack)
        dst.descriptions = ("B02_Blue", "B03_Green", "B04_Red", "B08_NIR", "B11_SWIR1", "B12_SWIR2", "SCL")

    info = {
        "scene_id": item.id,
        "satellite": item.properties.get("platform", "sentinel-2"),
        "provider": "AWS Earth Search v1 (Sentinel-2 L2A COGs / Copernicus)",
        "source_url": f"https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/{item.id}",
        "acquisition_date": str(item.properties.get("datetime", ""))[:10],
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "cloud_coverage": float(item.properties.get("eo:cloud_cover", -1.0)),
        "processing_baseline": str(item.properties.get("s2:processing_baseline", "")),
        "boa_offset_applied_flag": item.properties.get("earthsearch:boa_offset_applied"),
        "scaling": scaling_log,
        "crs": grid["crs"],
        "resolution_m": grid["resolution_m"],
        "file": str(out_tif),
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def download_landsat_scene_window(
    item: Any,
    grid: Dict[str, Any],
    out_tif: str | Path,
) -> Dict[str, Any]:
    """Stream required Landsat C2 L2 bands via COG range requests, harmonize to 30m UTM, and save GeoTIFF."""
    out_tif = Path(out_tif)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    meta_json = out_tif.with_suffix(".json")

    if out_tif.exists() and meta_json.exists():
        with open(meta_json, "r", encoding="utf-8") as f:
            return json.load(f)

    band_keys = ["blue", "green", "red", "nir08", "swir16", "swir22"]
    stack = np.zeros((7, grid["height"], grid["width"]), dtype=np.float32)
    scaling_log: Dict[str, Any] = {}

    for idx, key in enumerate(band_keys):
        asset = item.assets[key]
        rb = asset.extra_fields.get("raster:bands", [{}])[0]
        scale = float(rb.get("scale", 2.75e-05))
        offset = float(rb.get("offset", -0.2))
        raw_dn, src_nodata = _read_and_reproject_asset(
            asset.href, grid, resampling=Resampling.bilinear, dst_dtype=np.float32
        )
        valid = raw_dn > 0
        refl = raw_dn * scale + offset
        refl[~valid] = np.nan
        refl = np.clip(refl, 0.0, 1.0)
        stack[idx] = refl
        scaling_log[key] = {"scale": scale, "offset": offset, "src_nodata": src_nodata}

    qa_arr, _ = _read_and_reproject_asset(
        item.assets["qa_pixel"].href, grid, resampling=Resampling.nearest, dst_dtype=np.float32
    )
    stack[6] = qa_arr

    profile = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": 7,
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "compress": "deflate",
        "tiled": True,
        "nodata": np.nan,
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(stack)
        dst.descriptions = ("SR_B2_Blue", "SR_B3_Green", "SR_B4_Red", "SR_B5_NIR", "SR_B6_SWIR1", "SR_B7_SWIR2", "QA_PIXEL")

    info = {
        "scene_id": item.id,
        "satellite": item.properties.get("platform", "landsat"),
        "provider": "USGS Landsat C2 L2 via Microsoft Planetary Computer STAC",
        "source_url": f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items/{item.id}",
        "acquisition_date": str(item.properties.get("datetime", ""))[:10],
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "cloud_coverage": float(item.properties.get("eo:cloud_cover", -1.0)),
        "wrs_path": item.properties.get("landsat:wrs_path"),
        "wrs_row": item.properties.get("landsat:wrs_row"),
        "scaling": scaling_log,
        "crs": grid["crs"],
        "resolution_m": grid["resolution_m"],
        "file": str(out_tif),
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info
