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
    p.add_argument("--output", type=Path, help="Dossier neuf ; automatique en mode --report.")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--report", action="store_true", help="Rapport HTML d'une run ou campagne, sans relancer SAM.")
    p.add_argument("--latest", action="store_true", help="Dernière run/campagne du dossier indiqué (--report).")
    p.add_argument("--slices", type=int, default=3, help="Nombre d'aperçus par run, de 1 à 12 (--report).")
    p.add_argument("--metrics-only", action="store_true", help="Rapport sans ouvrir les TIFF ni les masques.")
    p.add_argument("--interactive", action="store_true", help="Ajouter toutes les coupes et un filtre par ID aux rapports guides.")
    a = p.parse_args()
    if a.report:
        if a.plot:
            p.error("--report inclut déjà les graphiques ; ne pas ajouter --plot.")
        from .reports.build import build_report
        report = build_report(a.run, a.output, latest=a.latest, slices=a.slices,
                              metrics_only=a.metrics_only, interactive=a.interactive)
        print(f"Rapport : {report}\nOuvrir dans le navigateur : {report.as_uri()}", flush=True)
    else:
        if a.latest or a.metrics_only or a.interactive or a.slices != 3:
            p.error("--latest, --metrics-only, --interactive et --slices nécessitent --report.")
        if a.output is None:
            p.error("--output est requis pour l'analyse CSV historique (ou utiliser --report).")
        analyze(a.run, a.output, a.plot)


if __name__ == "__main__":
    main()
