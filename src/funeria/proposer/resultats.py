"""Tableau comparatif des sorties d'une région, contre le GT brut et le GT « plein ».

python -m funeria.proposer.resultats --region R2
Relit runs/proposer640/<région>/*/labels.npy (U-Net seul, pipeline avec et sans fusion, ...).
Le GT brut est ajouré sur les os trabéculaires : il favorise le U-Net, qui imite cette texture.
Le GT « plein » (fermeture + trous bouchés par os) favorise au contraire les masques SAM2 pleins ;
la vérité se situe entre les deux, d'où les deux colonnes.
"""
from __future__ import annotations
import argparse
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .common import OUT_ROOT
from .evaluate import SOLID_RADIUS, evaluate, solid_labels

HEAD = ("config", "objets", "os GT retrouvés", "idem GT plein", "fusions >= 2 os",
        "objets sans os", "Dice", "Dice GT plein")


def compare(preds: dict, gt: np.ndarray, radius: int = SOLID_RADIUS) -> list[tuple]:
    """Une ligne par sortie : objets, os GT retrouvés (IoU >= 0,5), fusions, orphelins, Dice."""
    solid, planes = solid_labels(gt, radius), list(range(gt.shape[0]))
    rows = []
    for config, pred in preds.items():
        raw, full = evaluate(pred, gt, planes), evaluate(pred, solid, planes)
        found = lambda r: f"{r['found_large_iou50']}/{r['gt_large_objects']}"
        rows.append((config, raw["pred_objects"], found(raw), found(full),
                     raw["pred_merging_2plus_gt"], raw["pred_unmatched_iou10"],
                     f"{raw['all_slices']['dice']:.3f}", f"{full['all_slices']['dice']:.3f}"))
    return rows


def markdown(rows: list[tuple]) -> list[str]:
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return [line(HEAD), line(["---"] * len(HEAD)), *(line(row) for row in rows)]


def table(name: str, radius: int = SOLID_RADIUS) -> list[str]:
    folders = sorted(p for p in (OUT_ROOT / name).iterdir() if (p / "labels.npy").exists())
    region = load_region("640", REGIONS[name])
    try:
        preds = {p.name: np.load(p / "labels.npy") for p in folders}
        return markdown(compare(preds, np.asarray(region.labels), radius))
    finally:
        region.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", choices=list(REGIONS), default="R2")
    parser.add_argument("--radius", type=int, default=SOLID_RADIUS,
                        help="rayon de fermeture (voxels, grille 640) du GT plein")
    args = parser.parse_args(argv)
    print("\n".join(table(args.region, args.radius)))


if __name__ == "__main__":
    main()
