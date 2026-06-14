"""
utils.py — Core helpers for BhuMe land boundary correction.
Mirrors the starter-kit API so the rest of the code is portable.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import rowcol, xy
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
import shapely.affinity as affinity


# ─── constants ────────────────────────────────────────────────────────────────
WGS84 = "EPSG:4326"
WEBM  = "EPSG:3857"


# ─── village bundle ───────────────────────────────────────────────────────────
@dataclass
class Village:
    name: str
    plots: gpd.GeoDataFrame          # input.geojson in WGS84
    imagery: rasterio.DatasetReader  # imagery.tif  (web-mercator)
    boundaries: rasterio.DatasetReader  # boundaries.tif (web-mercator)
    truths: Optional[gpd.GeoDataFrame] = None  # example_truths.geojson


def load(village_dir: str | Path) -> Village:
    """Open a village data folder and return a Village bundle."""
    d = Path(village_dir)
    name = d.name

    plots = gpd.read_file(d / "input.geojson").to_crs(WGS84)
    imagery = rasterio.open(d / "imagery.tif")
    boundaries = rasterio.open(d / "boundaries.tif")

    truth_path = d / "example_truths.geojson"
    truths = gpd.read_file(truth_path).to_crs(WGS84) if truth_path.exists() else None

    return Village(name=name, plots=plots, imagery=imagery,
                   boundaries=boundaries, truths=truths)


# ─── coordinate helpers ───────────────────────────────────────────────────────
def lonlat_to_pixel(src: rasterio.DatasetReader,
                    lon: float, lat: float) -> tuple[int, int]:
    """Convert WGS84 lon/lat → pixel (col, row) in a rasterio dataset."""
    # reproject lon/lat point to the raster's CRS
    xs, ys = rasterio.warp.transform(WGS84, src.crs.to_string(), [lon], [lat])
    row, col = rowcol(src.transform, xs[0], ys[0])
    return int(col), int(row)


def pixel_to_lonlat(src: rasterio.DatasetReader,
                    col: int, row: int) -> tuple[float, float]:
    """Convert pixel (col, row) → WGS84 lon/lat."""
    x, y = xy(src.transform, row, col)
    lons, lats = rasterio.warp.transform(src.crs.to_string(), WGS84, [x], [y])
    return lons[0], lats[0]


# ─── patch extraction ─────────────────────────────────────────────────────────
def patch_for_plot(src: rasterio.DatasetReader,
                   geom,
                   pad_factor: float = 0.5
                   ) -> tuple[np.ndarray, rasterio.transform.Affine, tuple]:
    """
    Extract the pixel patch (RGB) from `src` covering `geom` (WGS84 polygon).
    Returns (rgb_array [H,W,3], window_transform, (row_off, col_off)).
    Padding is pad_factor × the plot's extent on each side.
    """
    # reproject geometry to raster CRS
    geom_repr = transform_geom(WGS84, src.crs.to_string(), mapping(geom))
    geom_s = shape(geom_repr)

    minx, miny, maxx, maxy = geom_s.bounds
    dx = (maxx - minx) * pad_factor
    dy = (maxy - miny) * pad_factor

    window = rasterio.windows.from_bounds(
        minx - dx, miny - dy, maxx + dx, maxy + dy,
        transform=src.transform
    )
    window = window.round_lengths().round_offsets()
    # clamp to dataset
    window = window.intersection(
        rasterio.windows.Window(0, 0, src.width, src.height)
    )

    data = src.read(window=window)          # (bands, H, W)
    win_transform = src.window_transform(window)

    # build RGB (handle 1-band or 3-band imagery)
    if data.shape[0] >= 3:
        rgb = np.moveaxis(data[:3], 0, -1)
    else:
        rgb = np.stack([data[0]] * 3, axis=-1)

    # normalise to uint8
    for c in range(3):
        ch = rgb[:, :, c].astype(float)
        lo, hi = ch.min(), ch.max()
        if hi > lo:
            ch = (ch - lo) / (hi - lo) * 255
        rgb[:, :, c] = ch.clip(0, 255).astype(np.uint8)

    row_off = int(window.row_off)
    col_off = int(window.col_off)
    return rgb.astype(np.uint8), win_transform, (row_off, col_off)


# ─── geometry helpers ─────────────────────────────────────────────────────────
def geom_to_raster_crs(src: rasterio.DatasetReader, geom) -> object:
    """Reproject a shapely geometry from WGS84 to the raster's CRS."""
    reproj = transform_geom(WGS84, src.crs.to_string(), mapping(geom))
    return shape(reproj)


def shift_geom(geom, dx_m: float, dy_m: float) -> object:
    """
    Shift a WGS84 geometry by (dx_m, dy_m) metres.
    Uses a local flat-earth approximation — accurate to <1 m over plot scales.
    """
    lat = geom.centroid.y
    deg_per_m_lat = 1.0 / 111_320.0
    deg_per_m_lon = 1.0 / (111_320.0 * math.cos(math.radians(lat)))
    return affinity.translate(geom,
                              xoff=dx_m * deg_per_m_lon,
                              yoff=dy_m * deg_per_m_lat)


def metres_between_centroids(g1, g2) -> float:
    """Approximate centroid distance in metres between two WGS84 geometries."""
    c1, c2 = g1.centroid, g2.centroid
    lat = (c1.y + c2.y) / 2
    dy = (c2.y - c1.y) * 111_320.0
    dx = (c2.x - c1.x) * 111_320.0 * math.cos(math.radians(lat))
    return math.sqrt(dx ** 2 + dy ** 2)


def iou(g1, g2) -> float:
    """Intersection over Union of two shapely geometries."""
    inter = g1.intersection(g2).area
    union = g1.union(g2).area
    return inter / union if union > 0 else 0.0


# ─── naive baseline ────────────────────────────────────────────────────────────
def global_median_shift(village: Village) -> tuple[float, float]:
    """
    Compute the median (dx, dy) offset in metres from example truths.
    Returns (dx_m, dy_m).
    """
    if village.truths is None or len(village.truths) == 0:
        return 0.0, 0.0

    truth_idx = village.truths.set_index("plot_number")
    offsets = []
    for _, row in village.plots.iterrows():
        pn = row["plot_number"]
        if pn not in truth_idx.index:
            continue
        official = row.geometry
        truth    = truth_idx.loc[pn, "geometry"]
        c_off    = official.centroid
        c_tru    = truth.centroid
        lat      = c_off.y
        dx = (c_tru.x - c_off.x) * 111_320.0 * math.cos(math.radians(lat))
        dy = (c_tru.y - c_off.y) * 111_320.0
        offsets.append((dx, dy))

    if not offsets:
        return 0.0, 0.0
    arr = np.array(offsets)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


# ─── output writer ─────────────────────────────────────────────────────────────
def write_predictions(path: str | Path, gdf: gpd.GeoDataFrame) -> None:
    """Save predictions.geojson in the required format."""
    required = {"plot_number", "status", "geometry"}
    missing  = required - set(gdf.columns)
    if missing:
        raise ValueError(f"GeoDataFrame missing columns: {missing}")

    out = gdf.copy()
    if "confidence" not in out.columns:
        out["confidence"] = None
    if "method_note" not in out.columns:
        out["method_note"] = ""

    out = out.to_crs(WGS84)
    out.to_file(str(path), driver="GeoJSON")
    print(f"✓ Wrote {len(out)} predictions → {path}")


# ─── scorer ───────────────────────────────────────────────────────────────────
def score(preds: gpd.GeoDataFrame, village: Village) -> dict:
    """
    Score predictions against example_truths.
    Returns a dict with keys: median_iou, median_centroid_err_m, auc_confidence.
    """
    if village.truths is None:
        print("No example truths available — cannot score.")
        return {}

    truth_idx = village.truths.set_index("plot_number")
    rows = []
    for _, pr in preds.iterrows():
        pn = pr["plot_number"]
        if pn not in truth_idx.index:
            continue
        truth   = truth_idx.loc[pn, "geometry"]
        pred_g  = pr["geometry"]
        i       = iou(pred_g, truth)
        dist    = metres_between_centroids(pred_g, truth)
        conf    = pr.get("confidence") or 0.5
        rows.append({"iou": i, "dist": dist, "conf": float(conf)})

    if not rows:
        print("No overlap between predictions and truths.")
        return {}

    ious  = np.array([r["iou"]  for r in rows])
    dists = np.array([r["dist"] for r in rows])
    confs = np.array([r["conf"] for r in rows])

    # AUC-like: does higher confidence → higher IoU?  (Spearman rank correlation)
    from scipy.stats import spearmanr
    rho, _ = spearmanr(confs, ious)

    result = {
        "n_scored":              len(rows),
        "median_iou":            float(np.median(ious)),
        "median_centroid_err_m": float(np.median(dists)),
        "spearman_conf_iou":     float(rho),
    }
    for k, v in result.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    return result
