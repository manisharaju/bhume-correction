"""
main.py — BhuMe boundary correction pipeline.

Usage:
    uv run main.py data/34855_vadnerbhairav_chandavad_nashik
"""
import sys
from pathlib import Path

from utils import load, write_predictions, score
from corrector import run_village


def process(village_dir: str) -> None:
    d = Path(village_dir)
    print(f"\n{'='*60}")
    print(f"Village: {d.name}")
    print(f"{'='*60}")

    village = load(d)
    print(f"Loaded {len(village.plots)} plots.")

    predictions = run_village(village, verbose=True)

    out_path = d / "predictions.geojson"
    write_predictions(out_path, predictions)

    print("\n── Self-score (example truths only) ──")
    score(predictions, village)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run main.py <village_dir>")
        sys.exit(1)

    for village_dir in sys.argv[1:]:
        process(village_dir)

    print("\nDone.")