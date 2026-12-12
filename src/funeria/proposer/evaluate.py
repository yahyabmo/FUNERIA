"""Évaluation contre TOUS les os GT de la région (pas un sous-ensemble suivi)."""
from __future__ import annotations
import numpy as np

LARGE = 1000      # voxels : « gros objets », même seuil que l'analyse des cubes D/E
SOLID_RADIUS = 3  # voxels (grille 640) : fermeture appliquée à chaque os pour le GT « plein »


def solid_labels(gt: np.ndarray, radius: int = SOLID_RADIUS) -> np.ndarray:
    """GT « plein » : fermeture puis trous bouchés de chaque os, coupe par coupe.

    Le GT des os trabéculaires est ajouré (≈ la moitié des voxels de leur enveloppe) : un U-Net
    imite cette texture, SAM2 rend des masques pleins. Ne comble que le fond, donc deux os
    ne fusionnent jamais.
    """
    from scipy import ndimage
    from skimage.morphology import disk
    out, element = gt.copy(), disk(radius)
    for label, box in enumerate(ndimage.find_objects(gt), start=1):
        if box is None:
            continue
        window = tuple(slice(max(s.start - radius, 0), s.stop + radius) for s in box[1:])
        for z in range(box[0].start, box[0].stop):
            part = gt[(z, *window)] == label
            if part.any():
                closed = ndimage.binary_closing(np.pad(part, radius), element)
                filled = ndimage.binary_fill_holes(closed[radius:-radius, radius:-radius])
                free = out[(z, *window)]
                free[filled & (free == 0)] = label
    return out


def _dice(p, g):
    s = int(p.sum()) + int(g.sum())
    return 2 * int((p & g).sum()) / s if s else float("nan")


def voxel_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred > 0, gt > 0
    tp = int((p & g).sum())
    return {"dice": _dice(p, g), "precision": tp / max(int(p.sum()), 1),
            "recall": tp / max(int(g.sum()), 1), "pred_voxels": int(p.sum()),
            "gt_voxels": int(g.sum())}


def overlaps(pred: np.ndarray, gt: np.ndarray):
    """IoU de chaque paire (prédit, GT) qui se recouvre."""
    both = (pred > 0) & (gt > 0)
    key = pred[both].astype(np.int64) * 65536 + gt[both].astype(np.int64)
    pairs, inter = np.unique(key, return_counts=True)
    p_ids, g_ids = pairs // 65536, pairs % 65536
    p_size = dict(zip(*np.unique(pred[pred > 0], return_counts=True)))
    g_size = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    iou = inter / (np.array([p_size[i] for i in p_ids]) + np.array([g_size[j] for j in g_ids]) - inter)
    return p_ids, g_ids, inter, iou, p_size, g_size


def evaluate(pred: np.ndarray, gt: np.ndarray, holdout_local: list[int]) -> dict:
    p_ids, g_ids, inter, iou, p_size, g_size = overlaps(pred, gt)
    best_g = {int(g): 0.0 for g in g_size}
    best_p = {int(p): 0.0 for p in p_size}
    for p, g, v in zip(p_ids, g_ids, iou):
        best_g[int(g)] = max(best_g[int(g)], float(v))
        best_p[int(p)] = max(best_p[int(p)], float(v))
    large = [g for g, s in g_size.items() if s >= LARGE]
    # Fusion : une instance prédite couvre >= 20 % de deux os GT ou plus.
    covered = {}
    for p, g, n in zip(p_ids, g_ids, inter):
        if n >= 0.2 * g_size[g]:
            covered.setdefault(int(p), set()).add(int(g))
    # Coupure : un gros os GT dont >= 2 instances prédites couvrent chacune >= 20 %.
    pieces = {}
    for p, g, n in zip(p_ids, g_ids, inter):
        if n >= 0.2 * g_size[g]:
            pieces[int(g)] = pieces.get(int(g), 0) + 1
    rec = lambda ids, t: sum(best_g[int(g)] >= t for g in ids) / max(len(ids), 1)
    return {
        "all_slices": voxel_scores(pred, gt),
        "holdout_slices": voxel_scores(pred[holdout_local], gt[holdout_local]),
        "gt_objects": len(g_size), "gt_large_objects": len(large),
        "pred_objects": len(p_size),
        "recall_iou50_all": rec(list(g_size), 0.5), "recall_iou50_large": rec(large, 0.5),
        "recall_iou25_large": rec(large, 0.25),
        "found_large_iou50": sum(best_g[int(g)] >= 0.5 for g in large),
        "pred_unmatched_iou10": sum(v < 0.1 for v in best_p.values()),
        "pred_merging_2plus_gt": sum(len(v) >= 2 for v in covered.values()),
        "gt_large_split_2plus": sum(pieces.get(int(g), 0) >= 2 for g in large),
        "median_best_iou_large": float(np.median([best_g[int(g)] for g in large])) if large else None,
    }
