"""Diagnostics simples sur les résultats enregistrés, indépendants des modèles."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from .metrics import confusion
from .io.json_utils import read_document, write_json


def analyze(run_dir: Path, output: Path, plot: bool = False):
    output.mkdir(parents=True, exist_ok=False)
    metadata = read_document(run_dir / "predictions/metadata.json")
    arr = np.load(run_dir / "predictions/union.npy", mmap_mode="r", allow_pickle=False)
    rows = []
    try:
        previous = None
        for i in range(len(arr)):
            current = arr[i].astype(bool)
            row = {"z": i + metadata["crop_bounds"]["z"][0], "area_pixels": int(current.sum()),
                   "adjacent_prediction_dice": None}
            if previous is not None:
                row["adjacent_prediction_dice"] = confusion(current, previous).scores()["dice"]
            previous = current
            rows.append(row)
    finally:
        arr._mmap.close()
    with (output / "coherence.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"note": "La cohérence entre prédictions n'est pas leur justesse.", "dice_query_min": None}
    metric_path = run_dir / "metrics_slices.csv"
    if metric_path.exists():
        with metric_path.open(encoding="utf-8") as f:
            scores = [float(r["dice"]) for r in csv.DictReader(f)
                      if r["subset"] == "query" and r["target"] == "union" and r["dice"]]
        summary["dice_query_min"] = min(scores) if scores else None
    write_json(output / "summary.json", summary)
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([r["z"] for r in rows], [r["area_pixels"] for r in rows])
        ax.set(xlabel="Indice Z dans le TIFF source", ylabel="Aire prédite (pixels)", title="Union des objets")
        fig.tight_layout()
        fig.savefig(output / "area.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    analyze(a.run, a.output, a.plot)


if __name__ == "__main__":
    main()
