"""Bilan 640³ : continuité des ID et qualité sur les seules régions tenues à part."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from ..interactive.volumes import REGIONS
from ..io.json_utils import read_document, write_json
from .common import SHAPE, volumes
from .evaluate import evaluate, voxel_scores
from .resultats import compare, HEAD


def continuity(labels: np.ndarray, reach: int) -> dict:
    """Statistiques Z des ID finaux, sans matérialiser le volume en RAM.

    Un ID présent sur plusieurs plans ne prouve pas qu'il s'agit du même os anatomique.
    Les trous en Z signalent une discontinuité, pas nécessairement une erreur.
    """
    first, last, occupied, gaps = {}, {}, {}, {}
    planes, foreground = [], 0
    for z, plane in enumerate(labels):
        ids, counts = np.unique(plane, return_counts=True)
        active = ids > 0
        foreground += int(counts[active].sum())
        if active.any():
            planes.append(z)
        for oid in ids[active]:
            oid = int(oid)
            first.setdefault(oid, z)
            gaps[oid] = max(gaps.get(oid, 0), z - last.get(oid, z - 1) - 1)
            last[oid] = z
            occupied[oid] = occupied.get(oid, 0) + 1
    spans = [last[i] - first[i] + 1 for i in first]
    return {"shape": list(labels.shape), "objects": len(first), "foreground_voxels": foreground,
            "nonempty_planes": planes,
            "objects_on_multiple_planes": sum(v > 1 for v in occupied.values()),
            "objects_longer_than_one_window": sum(v > 2 * reach + 1 for v in spans),
            "objects_with_z_gaps": sum(v > 0 for v in gaps.values()),
            "max_z_gap": max(gaps.values(), default=0), "max_z_span": max(spans, default=0),
            "median_z_span": float(np.median(spans)) if spans else None,
            "note": "Continuite structurelle des ID ; ne garantit pas leur justesse anatomique."}


def heldout_scores(labels, keys, gt) -> dict:
    regions = {}
    for name, crop in REGIONS.items():
        sl = tuple(slice(*pair) for pair in (crop.z, crop.y, crop.x))
        pred, truth = labels[sl], gt[sl]
        zs = np.arange(*crop.z)
        distance = np.min(np.abs(zs[:, None] - np.asarray(keys)[None, :]), axis=1)
        non_key = np.flatnonzero(distance > 0).tolist()
        row = evaluate(pred, truth, non_key or list(range(len(pred))))
        if not non_key:
            row["holdout_slices"] = None
        row["dice_by_distance_to_key"] = {
            str(int(d)): voxel_scores(pred[distance == d], truth[distance == d])
            for d in np.unique(distance)}
        row["raw_and_solid"] = dict(zip(HEAD, compare({"full640": pred}, truth)[0]))
        regions[name] = row
    return regions


def write_report(folder: Path, with_gt: bool = True) -> Path:
    info = read_document(folder / "result.json")
    labels = np.load(folder / "labels.npy", mmap_mode="r")
    if tuple(labels.shape) != SHAPE or info["crop_zyx"] != [[0, s] for s in SHAPE]:
        raise ValueError("Le bilan 640³ nécessite une prédiction couvrant exactement le volume entier.")
    report = {"continuity": continuity(labels, info["reach"]),
              "evaluation_scope": "R1-R3 uniquement ; le reste a servi a entrainer le U-Net."}
    if with_gt:
        report["heldout_regions"] = heldout_scores(labels, info["key_indices"], volumes()[1])
    else:
        report["evaluation_scope"] = "GT non evalue (--no-eval)."
    path = folder / "scale_report.json"
    write_json(path, report)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="dossier du run FULL640")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args(argv)
    print(write_report(args.folder, not args.no_eval))


if __name__ == "__main__":
    main()
