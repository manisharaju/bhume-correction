"""
quickstart.py — Run the full pipeline on one village and print a score summary.
Mirrors the official starter-kit quickstart.

Usage:
    uv run quickstart.py data/34855_vadnerbhairav_chandavad_nashik
"""
import sys
from pathlib import Path
from PIL import Image
import numpy as np

from utils import load, patch_for_plot, write_predictions, score, global_median_shift, shift_geom
from corrector import run_village
import geopandas as gpd


def main(village_dir: str) -> None:
    d = Path(village_dir)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f"Loading village: {d.name}")
    village = load(d)
    print(f"  {len(village.plots)} plots loaded.")

    # ── peek at one plot ──────────────────────────────────────────────────────
    sample = village.plots.iloc[0]
    print(f"\nSample plot: {sample['plot_number']}")
    print(f"  map_area_sqm:      {sample.get('map_area_sqm')}")
    print(f"  recorded_area_sqm: {sample.get('recorded_area_sqm')}")

    rgb, _, _ = patch_for_plot(village.imagery, sample.geometry, pad_factor=0.5)
    img = Image.fromarray(rgb)
    out_img = d / "patch_example.png"
    img.save(str(out_img))
    print(f"  Saved patch image → {out_img}")

    # ── naive baseline (global median shift) ─────────────────────────────────
    dx, dy = global_median_shift(village)
    print(f"\nNaive baseline shift: dx={dx:.1f} m, dy={dy:.1f} m")

    naive_records = []
    for _, row in village.plots.iterrows():
        naive_records.append({
            "plot_number": row["plot_number"],
            "status":      "corrected",
            "geometry":    shift_geom(row.geometry, dx, dy),
            "confidence":  0.5,
            "method_note": "global_median_shift",
        })
    naive_gdf = gpd.GeoDataFrame(naive_records, crs="EPSG:4326")

    print("\n── Naive baseline score ──")
    naive_result = score(naive_gdf, village)

    # ── full corrector ────────────────────────────────────────────────────────
    print("\n── Running full corrector ──")
    predictions = run_village(village, verbose=True)

    out_path = d / "predictions.geojson"
    write_predictions(out_path, predictions)

    print("\n── Full corrector score ──")
    full_result = score(predictions, village)

    # ── comparison ───────────────────────────────────────────────────────────
    if naive_result and full_result:
        naive_iou = naive_result.get("median_iou", 0)
        full_iou  = full_result.get("median_iou", 0)
        print(f"\nmedian IoU  naive={naive_iou:.3f}  full={full_iou:.3f}  "
              f"improvement={full_iou - naive_iou:+.3f}")
        naive_rho = naive_result.get("spearman_conf_iou", 0)
        full_rho  = full_result.get("spearman_conf_iou", 0)
        print(f"Spearman ρ  naive={naive_rho:.3f}  full={full_rho:.3f} "
              f"(higher = better calibration)")

    print("\nDone. predictions.geojson written.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run quickstart.py <village_dir>")
        sys.exit(1)
    main(sys.argv[1])
