"""Preprocessing pipeline: cloud masking, indices, RGI rasterization, patching, and normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize

from .utils import save_json

# Sentinel-2 SCL classes excluded: 0=NoData, 1=Saturated, 3=CloudShadow, 8=CloudMed, 9=CloudHigh, 10=ThinCirrus
S2_INVALID_SCL = {0, 1, 3, 8, 9, 10}


def rasterize_rgi_mask(
    rgi_gdf: gpd.GeoDataFrame,
    grid: Dict[str, Any],
    out_tif: str | Path | None = None,
) -> np.ndarray:
    """Rasterize RGI 6.0 polygons onto the exact 30 m UTM study grid."""
    gdf_utm = rgi_gdf.to_crs(grid["crs"])
    shapes = [(geom, 1) for geom in gdf_utm.geometry if geom is not None and not geom.is_empty]
    mask = rasterize(
        shapes=shapes,
        out_shape=(grid["height"], grid["width"]),
        transform=grid["transform"],
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    if out_tif is not None:
        out_tif = Path(out_tif)
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        profile = {
            "driver": "GTiff",
            "height": grid["height"],
            "width": grid["width"],
            "count": 1,
            "dtype": "uint8",
            "crs": grid["crs"],
            "transform": grid["transform"],
            "compress": "deflate",
        }
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(mask, 1)
    return mask


def compute_8ch_and_valid_mask(
    scene_tif: str | Path,
    sensor: str = "sentinel2",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load harmonized 7-band GeoTIFF and compute 8-channel input tensor + valid pixel mask."""
    with rasterio.open(scene_tif) as src:
        arr = src.read()  # [7, H, W]

    bands = arr[:6].astype(np.float32)  # B02, B03, B04, B08, B11, B12
    qa_band = arr[6]

    finite_mask = np.all(np.isfinite(bands), axis=0) & (np.sum(bands, axis=0) > 0.0)
    if sensor == "sentinel2":
        scl_int = np.rint(np.nan_to_num(qa_band, nan=0.0)).astype(np.int32)
        qa_valid = ~np.isin(scl_int, list(S2_INVALID_SCL))
    elif sensor == "landsat":
        qa_int = np.rint(np.nan_to_num(qa_band, nan=1.0)).astype(np.uint16)
        # Bit 0=Fill, Bit 2=Cirrus, Bit 3=Cloud, Bit 5=Snow.
        # Note: Bit 4 (Cloud Shadow) & Bit 1 (Dilated Cloud) are not masked because CFMask
        # systematically misclassifies steep Himalayan terrain shadows and bright glacier ice.
        fill_or_cirrus = (qa_int & ((1 << 0) | (1 << 2))) != 0
        non_snow_cloud = ((qa_int & (1 << 3)) != 0) & ((qa_int & (1 << 5)) == 0)
        qa_valid = ~(fill_or_cirrus | non_snow_cloud)
    else:
        raise ValueError(f"Unsupported sensor: {sensor}")

    valid_mask = (finite_mask & qa_valid).astype(np.uint8)

    green = bands[1]
    red = bands[2]
    nir = bands[3]
    swir1 = bands[4]

    eps = 1e-6
    ndsi = np.where(
        valid_mask > 0,
        np.clip((green - swir1) / (green + swir1 + eps), -1.0, 1.0),
        0.0,
    ).astype(np.float32)
    ndvi = np.where(
        valid_mask > 0,
        np.clip((nir - red) / (nir + red + eps), -1.0, 1.0),
        0.0,
    ).astype(np.float32)

    bands_clean = np.where(valid_mask[None, :, :] > 0, np.nan_to_num(bands, nan=0.0), 0.0).astype(np.float32)
    tensor_8ch = np.concatenate([bands_clean, ndsi[None, :, :], ndvi[None, :, :]], axis=0)
    return tensor_8ch, valid_mask


def extract_candidate_windows(
    height: int,
    width: int,
    patch_size: int,
    stride: int,
) -> List[Tuple[int, int]]:
    """Generate deterministic top-left (row, col) patch windows across the scene grid."""
    rows = list(range(0, max(1, height - patch_size + 1), stride))
    cols = list(range(0, max(1, width - patch_size + 1), stride))
    return [(r, c) for r in rows for c in cols]


def select_balanced_patches(
    candidates: List[Dict[str, Any]],
    target_count: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select exact target_count patches with balanced scene + glacier representation."""
    if len(candidates) < target_count:
        raise RuntimeError(
            f"Only {len(candidates)} valid candidate patches found, fewer than target {target_count}."
        )
    if len(candidates) == target_count:
        return candidates

    rng = np.random.default_rng(seed)
    df = pd.DataFrame(candidates)

    # Stratify equally across scenes, preserving glacier-bearing & terrain patches
    scenes = df["source_scene"].unique().tolist()
    per_scene = target_count // len(scenes)
    remainder = target_count % len(scenes)

    selected_indices: List[int] = []
    for i, sc in enumerate(scenes):
        quota = per_scene + (1 if i < remainder else 0)
        sub = df[df["source_scene"] == sc]
        # Prefer high-valid-fraction and diverse glacier coverage (top quantiles + stratified sample)
        glacier_sub = sub[sub["glacier_fraction"] >= 0.01]
        terrain_sub = sub[sub["glacier_fraction"] < 0.01]
        n_glacier = min(len(glacier_sub), int(round(quota * 0.80)))
        n_terrain = min(len(terrain_sub), quota - n_glacier)
        if n_glacier + n_terrain < quota:
            n_glacier = min(len(glacier_sub), quota - n_terrain)

        g_idx = rng.choice(glacier_sub.index.to_numpy(), size=n_glacier, replace=False).tolist() if n_glacier > 0 else []
        t_idx = rng.choice(terrain_sub.index.to_numpy(), size=n_terrain, replace=False).tolist() if n_terrain > 0 else []
        chosen = g_idx + t_idx
        if len(chosen) < quota:
            rem_pool = list(set(sub.index.tolist()) - set(chosen))
            take = min(len(rem_pool), quota - len(chosen))
            if take > 0:
                extra = rng.choice(np.array(rem_pool), size=take, replace=False).tolist()
                chosen.extend(extra)
        selected_indices.extend(chosen)

    # Top up if any scene had fewer than quota
    if len(selected_indices) < target_count:
        rem_pool = list(set(df.index.tolist()) - set(selected_indices))
        take = min(len(rem_pool), target_count - len(selected_indices))
        if take > 0:
            extra = rng.choice(np.array(rem_pool), size=take, replace=False).tolist()
            selected_indices.extend(extra)

    return [candidates[idx] for idx in sorted(selected_indices[:target_count])]


def build_and_save_dataset(
    cfg: Dict[str, Any],
    grid: Dict[str, Any],
    s2_meta_map: Dict[str, Dict[str, Any]],
    landsat_meta: Dict[str, Any],
    rgi_mask: np.ndarray,
    paths: Dict[str, Path],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Preprocess all scenes, normalize using training data only, save .npz patches and manifest."""
    patch_size = int(cfg["study_area"]["patch_size"])
    min_valid = float(cfg["dataset"]["min_valid_fraction"])
    seed = int(cfg["project"]["seed"])
    transform = grid["transform"]
    to_wgs84 = Transformer.from_crs(grid["crs"], "EPSG:4326", always_xy=True)

    # 1. Load Landsat comparison valid mask first (mosaic same-pass WRS 146038+146039 if available)
    ls_8ch, ls_valid = compute_8ch_and_valid_mask(landsat_meta["file"], sensor="landsat")
    ls_scene_label = landsat_meta["scene_id"]
    ls_companion_tif = paths["raw_landsat"] / "LC09_L2SP_146039_20241026_02_T1_gangotri_30m.tif"
    if ls_companion_tif.exists() and "146038_20241026" in ls_scene_label:
        ls_8ch_b, ls_valid_b = compute_8ch_and_valid_mask(ls_companion_tif, sensor="landsat")
        fill_mask = (ls_valid == 0) & (ls_valid_b == 1)
        if np.any(fill_mask):
            ls_8ch[:, fill_mask] = ls_8ch_b[:, fill_mask]
            ls_valid[fill_mask] = 1
            ls_scene_label = "LC09_L2SP_146038_20241026_02_T1+LC09_L2SP_146039_20241026_02_T1"
            print(f"[landsat] Mosaicked same-pass 146038+146039 -> valid study coverage={ls_valid.mean():.4f}")

    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    split_tensors: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    landsat_paired_tensors: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for split_name in ("train", "validation", "test"):
        stride = int(cfg["dataset"]["strides"][split_name])
        windows = extract_candidate_windows(grid["height"], grid["width"], patch_size, stride)
        scene_ids = cfg["scenes"][split_name]
        candidates: List[Dict[str, Any]] = []
        scene_valid_cache: Dict[str, np.ndarray] = {}

        for scene_id in scene_ids:
            smeta = s2_meta_map[scene_id]
            _, s2_valid = compute_8ch_and_valid_mask(smeta["file"], sensor="sentinel2")
            scene_valid_cache[scene_id] = (
                (s2_valid & ls_valid).astype(np.uint8) if split_name == "test" else s2_valid
            )
            v_full = scene_valid_cache[scene_id]

            for row, col in windows:
                r1, c1 = row + patch_size, col + patch_size
                v_common = v_full[row:r1, col:c1]
                valid_frac = float(v_common.mean())
                if valid_frac < min_valid:
                    continue

                m_patch = rgi_mask[row:r1, col:c1]
                glacier_frac = float(m_patch[v_common > 0].mean()) if np.any(v_common > 0) else 0.0

                x0, y0 = transform * (col, row)
                x1, y1 = transform * (c1, r1)
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                clon, clat = to_wgs84.transform(cx, cy)

                candidates.append(
                    {
                        "split": split_name,
                        "source_scene": scene_id,
                        "row": row,
                        "col": col,
                        "valid_fraction": valid_frac,
                        "glacier_fraction": glacier_frac,
                        "center_lon": float(clon),
                        "center_lat": float(clat),
                        "utm_bounds": [float(x0), float(y1), float(x1), float(y0)],
                    }
                )

        target_n = int(cfg["dataset"]["target_counts"][split_name])
        print(f"[{split_name}] {len(candidates)} valid candidate patches found across {len(scene_ids)} scenes (target={target_n})")
        chosen = select_balanced_patches(candidates, target_n, seed=seed)

        # Group selected windows by scene so each scene raster is loaded once
        by_scene: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
        for idx, item in enumerate(chosen):
            item["patch_id"] = f"s2_{split_name}_{idx:04d}"
            by_scene.setdefault(item["source_scene"], []).append((idx, item))

        ordered_s2: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None] * len(chosen)
        ordered_ls: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None] * len(chosen)

        for scene_id, entries in by_scene.items():
            s2_8ch, _ = compute_8ch_and_valid_mask(s2_meta_map[scene_id]["file"], sensor="sentinel2")
            v_full = scene_valid_cache[scene_id]
            for idx, item in entries:
                r0, c0 = item["row"], item["col"]
                r1, c1 = r0 + patch_size, c0 + patch_size
                m_patch = rgi_mask[r0:r1, c0:c1][None, :, :]
                v_patch = v_full[r0:r1, c0:c1][None, :, :]
                ordered_s2[idx] = (s2_8ch[:, r0:r1, c0:c1].copy(), m_patch.copy(), v_patch.copy())
                if split_name == "test":
                    ordered_ls[idx] = (ls_8ch[:, r0:r1, c0:c1].copy(), m_patch.copy(), v_patch.copy())

        split_records[split_name] = chosen
        split_tensors[split_name] = [x for x in ordered_s2 if x is not None]
        if split_name == "test":
            landsat_paired_tensors = [x for x in ordered_ls if x is not None]

    # 2. Compute channel normalization statistics strictly on TRAINING data (valid pixels only)
    ch_sum = np.zeros(8, dtype=np.float64)
    ch_sq = np.zeros(8, dtype=np.float64)
    n_valid_total = 0

    for img, _, vmask in split_tensors["train"]:
        v = vmask[0] > 0
        cnt = int(v.sum())
        if cnt == 0:
            continue
        vals = img[:, v]  # [8, cnt]
        ch_sum += vals.sum(axis=1, dtype=np.float64)
        ch_sq += np.square(vals, dtype=np.float64).sum(axis=1)
        n_valid_total += cnt

    mean = (ch_sum / max(1, n_valid_total)).astype(np.float32)
    var = (ch_sq / max(1, n_valid_total)) - np.square(mean, dtype=np.float64)
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)

    norm_stats = {
        "channels": cfg["dataset"]["channels"],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "train_valid_pixels": int(n_valid_total),
    }
    save_json(norm_stats, paths["metadata"] / "norm_stats.json")

    # 3. Normalize using train mean/std, zero invalid pixels, save compressed .npz files, and build manifest
    manifest_rows: List[Dict[str, Any]] = []
    dir_map = {
        "train": paths["proc_train"],
        "validation": paths["proc_val"],
        "test": paths["proc_test"],
    }
    for d in list(dir_map.values()) + [paths["proc_landsat"]]:
        for old_fp in d.glob("*.npz"):
            old_fp.unlink()

    def _save_patch(out_dir: Path, patch_id: str, raw_img: np.ndarray, mask: np.ndarray, vmask: np.ndarray) -> None:
        norm_img = (raw_img - mean[:, None, None]) / std[:, None, None]
        norm_img = np.where(vmask > 0, norm_img, 0.0).astype(np.float32)
        np.savez_compressed(
            out_dir / f"{patch_id}.npz",
            image=norm_img,
            raw_image=raw_img.astype(np.float32),
            mask=mask.astype(np.uint8),
            valid_mask=vmask.astype(np.uint8),
        )

    for split_name in ("train", "validation", "test"):
        out_dir = dir_map[split_name]
        for rec, (img, mask, vmask) in zip(split_records[split_name], split_tensors[split_name]):
            pid = rec["patch_id"]
            _save_patch(out_dir, pid, img, mask, vmask)
            smeta = s2_meta_map[rec["source_scene"]]
            manifest_rows.append(
                {
                    "patch_id": pid,
                    "dataset_split": split_name,
                    "sensor": "Sentinel-2 MSI",
                    "dataset_provider": smeta["provider"],
                    "original_source_url": smeta["source_url"],
                    "satellite_name": smeta["satellite"],
                    "product_scene_id": rec["source_scene"],
                    "acquisition_date": smeta["acquisition_date"],
                    "download_date": smeta["download_date"],
                    "cloud_coverage_pct": smeta["cloud_coverage"],
                    "spatial_resolution_m": smeta["resolution_m"],
                    "center_lon": round(rec["center_lon"], 6),
                    "center_lat": round(rec["center_lat"], 6),
                    "utm_bounds_m": str([round(v, 1) for v in rec["utm_bounds"]]),
                    "crs": grid["crs"],
                    "row_px": rec["row"],
                    "col_px": rec["col"],
                    "valid_fraction": round(rec["valid_fraction"], 4),
                    "glacier_fraction": round(rec["glacier_fraction"], 4),
                    "license_citation": "Copernicus Sentinel-2 L2A (CC BY-SA / Copernicus Open License); RGI 6.0 (GLIMS/NSIDC, CC BY 4.0)",
                }
            )

    # Save paired Landsat patches matching exact test coordinates
    for idx, (rec, (ls_img, mask, vmask)) in enumerate(zip(split_records["test"], landsat_paired_tensors)):
        ls_pid = f"ls_paired_{idx:04d}"
        _save_patch(paths["proc_landsat"], ls_pid, ls_img, mask, vmask)
        manifest_rows.append(
            {
                "patch_id": ls_pid,
                "dataset_split": "landsat_paired",
                "sensor": "Landsat 8/9 OLI",
                "dataset_provider": landsat_meta["provider"],
                "original_source_url": landsat_meta["source_url"],
                "satellite_name": landsat_meta["satellite"],
                "product_scene_id": ls_scene_label,
                "acquisition_date": landsat_meta["acquisition_date"],
                "download_date": landsat_meta["download_date"],
                "cloud_coverage_pct": landsat_meta["cloud_coverage"],
                "spatial_resolution_m": landsat_meta["resolution_m"],
                "center_lon": round(rec["center_lon"], 6),
                "center_lat": round(rec["center_lat"], 6),
                "utm_bounds_m": str([round(v, 1) for v in rec["utm_bounds"]]),
                "crs": grid["crs"],
                "row_px": rec["row"],
                "col_px": rec["col"],
                "valid_fraction": round(rec["valid_fraction"], 4),
                "glacier_fraction": round(rec["glacier_fraction"], 4),
                "license_citation": "USGS Landsat Collection 2 Level-2 (Public Domain); Planetary Computer STAC; RGI 6.0",
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(paths["metadata"] / "dataset_manifest.csv", index=False)

    # Compute spatial overlap documentation across temporal splits
    train_coords = {(r["row"], r["col"]) for r in split_records["train"]}
    val_coords = {(r["row"], r["col"]) for r in split_records["validation"]}
    test_coords = {(r["row"], r["col"]) for r in split_records["test"]}
    overlap_info = {
        "total_patches": int(len(manifest_df)),
        "counts": {
            "train": len(split_records["train"]),
            "validation": len(split_records["validation"]),
            "test": len(split_records["test"]),
            "landsat_paired": len(landsat_paired_tensors),
        },
        "study_grid": {
            "crs": grid["crs"],
            "resolution_m": grid["resolution_m"],
            "width_px": grid["width"],
            "height_px": grid["height"],
            "bounds_utm": grid["bounds_utm"],
        },
        "temporal_overlap_note": (
            "Splits are separated strictly by acquisition year (2021-2022 train, 2023 val, 2024 test). "
            "Because all observations cover the same Gangotri Glacier basin, multi-year splits share basin geography "
            "but capture distinct annual snowlines, illumination, and atmospheric states."
        ),
        "exact_grid_coord_overlap_counts": {
            "train_vs_val_exact_origin": len(train_coords & val_coords),
            "train_vs_test_exact_origin": len(train_coords & test_coords),
            "val_vs_test_exact_origin": len(val_coords & test_coords),
        },
    }
    save_json(overlap_info, paths["metadata"] / "dataset_summary.json")
    return manifest_df, overlap_info
