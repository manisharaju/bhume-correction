"""
corrector.py — Per-plot boundary correction engine.

Strategy (layered, from cheapest to most expensive):
  1. Area-ratio filter  →  flag plots with severe area mismatch (placement won't help)
  2. Global shift seed  →  start every plot at the median village drift
  3. Cross-correlation  →  refine shift using boundary-hint raster (fast, no ML)
  4. Edge alignment     →  fine-tune against satellite gradient edges
  5. Confidence model   →  combine multiple signals into a calibrated score
"""
from __future__ import annotations

import math
import warnings
from typing import Optional

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from scipy.ndimage import sobel, gaussian_filter
from scipy.signal import fftconvolve
from shapely.geometry import mapping, shape
from rasterio.warp import transform_geom

from utils import (
    Village, WGS84, shift_geom, iou,
    patch_for_plot, geom_to_raster_crs,
    global_median_shift, metres_between_centroids,
)

warnings.filterwarnings("ignore")


# ─── tuneable parameters ──────────────────────────────────────────────────────
AREA_RATIO_LOW   = 0.5
AREA_RATIO_HIGH  = 2.0
MAX_SEARCH_M     = 60.0
XCORR_STEPS      = 1
EDGE_SIGMA       = 1.5
MIN_CONFIDENCE   = 0.05
MAX_CONFIDENCE   = 0.92


# ─── helpers ──────────────────────────────────────────────────────────────────
def _metres_per_pixel(src: rasterio.DatasetReader) -> float:
    return abs(src.transform.a)


def _rasterise_geom(geom, transform, shape_hw) -> np.ndarray:
    from rasterio.features import rasterize
    mask = rasterize(
        [(mapping(geom), 1)],
        out_shape=shape_hw,
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    return mask.astype(bool)


def _edge_image(gray: np.ndarray, sigma: float = EDGE_SIGMA) -> np.ndarray:
    blurred = gaussian_filter(gray.astype(float), sigma=sigma)
    sx = sobel(blurred, axis=1)
    sy = sobel(blurred, axis=0)
    return np.hypot(sx, sy)


def _xcorr_shift(template: np.ndarray, search: np.ndarray) -> tuple[int, int, float]:
    t = template - template.mean()
    s = search   - search.mean()
    corr = fftconvolve(s, t[::-1, ::-1], mode="same")
    corr_norm = corr / (corr.std() + 1e-9)
    idx = np.unravel_index(np.argmax(corr_norm), corr_norm.shape)
    cy, cx = corr_norm.shape[0] // 2, corr_norm.shape[1] // 2
    dr = idx[0] - cy
    dc = idx[1] - cx
    peak = float(corr_norm[idx]) / (corr_norm.shape[0] * 0.1 + 1)
    peak = max(0.0, min(1.0, peak))
    return int(dr), int(dc), peak


# ─── area-ratio flag ──────────────────────────────────────────────────────────
def area_ratio_ok(plot_row) -> tuple[bool, float]:
    map_area = plot_row.get("map_area_sqm") or plot_row.geometry.area * 1e10
    rec_area = plot_row.get("recorded_area_sqm")
    pot_kb   = (plot_row.get("pot_kharaba_ha") or 0) * 10_000

    if not rec_area or rec_area <= 0:
        return True, 1.0

    full_area = rec_area + pot_kb
    if full_area <= 0:
        return True, 1.0

    ratio = map_area / full_area
    ok = AREA_RATIO_LOW <= ratio <= AREA_RATIO_HIGH
    return ok, ratio


# ─── cross-correlation drift estimator ───────────────────────────────────────
def estimate_shift_xcorr(village: Village, geom, seed_dx: float = 0.0, seed_dy: float = 0.0) -> tuple[float, float, float]:
    mpp = _metres_per_pixel(village.boundaries)

    try:
        b_patch, b_tf, _ = patch_for_plot(village.boundaries, geom, pad_factor=0.8)
    except Exception:
        return seed_dx, seed_dy, 0.1

    b_gray = b_patch[:, :, 0].astype(float)
    geom_r = geom_to_raster_crs(village.boundaries, geom)
    H, W   = b_gray.shape
    mask   = _rasterise_geom(geom_r, b_tf, (H, W)).astype(float)

    from scipy.ndimage import binary_erosion
    interior = binary_erosion(mask, iterations=2)
    ring = (mask.astype(bool) & ~interior).astype(float)

    if ring.sum() < 10 or b_gray.std() < 1e-3:
        return seed_dx, seed_dy, 0.1

    dr, dc, peak = _xcorr_shift(ring, b_gray)

    max_px = MAX_SEARCH_M / mpp
    dr = float(np.clip(dr, -max_px, max_px))
    dc = float(np.clip(dc, -max_px, max_px))

    dy_m = -dr * mpp
    dx_m =  dc * mpp

    dx_final = 0.3 * seed_dx + 0.7 * dx_m
    dy_final = 0.3 * seed_dy + 0.7 * dy_m

    return dx_final, dy_final, peak


# ─── edge-alignment fine-tuner ────────────────────────────────────────────────
def refine_with_edges(village: Village, geom, dx_m: float, dy_m: float, search_m: float = 8.0, steps: int = 5) -> tuple[float, float, float]:
    try:
        img_patch, img_tf, _ = patch_for_plot(village.imagery, geom, pad_factor=0.6)
    except Exception:
        return dx_m, dy_m, 0.1

    gray  = img_patch.mean(axis=2)
    edges = _edge_image(gray)
    if edges.max() < 1e-3:
        return dx_m, dy_m, 0.1
    edges /= edges.max()

    H, W = gray.shape
    best_score = -1.0
    best_dx, best_dy = dx_m, dy_m

    offsets = np.linspace(-search_m, search_m, steps)
    for ddx in offsets:
        for ddy in offsets:
            candidate = shift_geom(geom, dx_m + ddx, dy_m + ddy)
            cand_r    = geom_to_raster_crs(village.imagery, candidate)
            try:
                ring_mask = _rasterise_geom(cand_r, img_tf, (H, W))
                from scipy.ndimage import binary_erosion
                interior  = binary_erosion(ring_mask, iterations=1)
                ring      = ring_mask & ~interior
                if ring.sum() == 0:
                    continue
                score = float(edges[ring].mean())
                if score > best_score:
                    best_score = score
                    best_dx, best_dy = dx_m + ddx, dy_m + ddy
            except Exception:
                continue

    return best_dx, best_dy, float(np.clip(best_score, 0, 1))


# ─── confidence model ─────────────────────────────────────────────────────────
def compute_confidence(xcorr_peak: float, edge_score: float, area_ratio: float, shift_magnitude_m: float) -> float:
    ar_score = 1.0 - min(1.0, abs(area_ratio - 1.0))
    shift_penalty = max(0.0, 1.0 - shift_magnitude_m / 80.0)
    conf = (
        0.35 * xcorr_peak +
        0.35 * edge_score +
        0.20 * ar_score +
        0.10 * shift_penalty
    )
    return float(np.clip(conf, MIN_CONFIDENCE, MAX_CONFIDENCE))


# ─── main per-plot corrector ──────────────────────────────────────────────────
def correct_plot(village: Village, plot_row, seed_dx: float = 0.0, seed_dy: float = 0.0) -> dict:
    geom = plot_row.geometry

    ar_ok, ratio = area_ratio_ok(plot_row)
    if not ar_ok:
        return {
            "status":      "flagged",
            "geometry":    geom,
            "confidence":  None,
            "method_note": f"area_ratio={ratio:.2f} outside [{AREA_RATIO_LOW},{AREA_RATIO_HIGH}]",
        }

    dx, dy, xcorr_peak = estimate_shift_xcorr(village, geom, seed_dx, seed_dy)
    dx, dy, edge_score = refine_with_edges(village, geom, dx, dy)
    shift_m = math.sqrt(dx ** 2 + dy ** 2)
    conf = compute_confidence(xcorr_peak, edge_score, ratio, shift_m)

    if conf < 0.20 or shift_m < 0.5:
        return {
            "status":     "flagged",
            "geometry":   geom,
            "confidence": None,
            "method_note": f"low confidence ({conf:.2f}) or negligible shift ({shift_m:.1f} m)",
        }

    corrected_geom = shift_geom(geom, dx, dy)
    return {
        "status":      "corrected",
        "geometry":    corrected_geom,
        "confidence":  round(conf, 4),
        "method_note": f"xcorr_peak={xcorr_peak:.2f}, edge_score={edge_score:.2f}, area_ratio={ratio:.2f}, shift=({dx:.1f},{dy:.1f})m",
    }


# ─── village-level runner ─────────────────────────────────────────────────────
def run_village(village: Village, verbose: bool = True) -> gpd.GeoDataFrame:
    seed_dx, seed_dy = global_median_shift(village)
    if verbose:
        print(f"Village seed shift: dx={seed_dx:.1f} m, dy={seed_dy:.1f} m")

    records = []
    n = len(village.plots)

    for i, (_, row) in enumerate(village.plots.iterrows()):
        if verbose and i % 100 == 0:
            print(f"  [{i}/{n}] {row['plot_number']} ...")
        result = correct_plot(village, row, seed_dx=seed_dx, seed_dy=seed_dy)
        records.append({"plot_number": row["plot_number"], **result})

    gdf = gpd.GeoDataFrame(records, crs=WGS84)

    if verbose:
        corrected = sum(1 for r in records if r["status"] == "corrected")
        flagged   = sum(1 for r in records if r["status"] == "flagged")
        print(f"\n  corrected={corrected}  flagged={flagged}  total={n}")

    return gdf