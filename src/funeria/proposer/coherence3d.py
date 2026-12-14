"""Brique 5 : tableau de bord de la cohérence 3D d'une segmentation en instances.

python -m funeria.proposer.coherence3d runs/vue/R1 runs/vue/R2 [--oracles]

Chaque dossier contient pipeline.npy (prédiction) et gt_plein.npy (référence), comme les
exports de `export_vue`. Mesures, sur les gros os du GT (au moins 1000 voxels) :
- os retrouvés : un objet à IoU 3D >= 0,5 ;
- os 3D propres (mesure principale) : retrouvé, couvert par ce même objet sur toute sa hauteur
  (aucun changement d'objet en Z) et cet objet ne couvre pas 20 % ou plus d'un autre os ;
- changements d'identité : coupe par coupe, l'objet qui couvre l'os en majorité (au moins 30 %
  de sa section) ; on compte les changements en montant en Z, et les os concernés ;
- VOI split / VOI merge (bits), sur les voxels d'os du GT : split = H(prédiction | GT), grand si
  les os sont découpés ou changent d'objet ; merge = H(GT | prédiction), grand si un objet
  mélange plusieurs os.
Avec --oracles, les mêmes mesures sur trois corrections parfaites tirées du GT : identité
parfaite (les objets d'un même os réunis), séparation parfaite (les objets mélangés recoupés
selon le GT), et les deux.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

LARGE, IOU, OVER, MAJ = 1000, 0.5, 0.2, 0.3


def contingency(pred, gt):
    sel = (pred > 0) & (gt > 0)
    key = pred[sel].astype(np.int64) * 65536 + gt[sel].astype(np.int64)
    pairs, inter = np.unique(key, return_counts=True)
    return pairs // 65536, pairs % 65536, inter


def voi(pred, gt):
    """(split, merge) en bits, sur les voxels où le GT est un os."""
    sel = gt > 0
    p, g = pred[sel].astype(np.int64), gt[sel].astype(np.int64)
    n = p.size
    pairs, c = np.unique(p * 65536 + g, return_counts=True)
    pj = c / n
    _, p_inv = np.unique(pairs // 65536, return_inverse=True)
    _, g_inv = np.unique(pairs % 65536, return_inverse=True)
    pm_p = np.bincount(p_inv, weights=pj)
    pm_g = np.bincount(g_inv, weights=pj)
    h_joint = -(pj * np.log2(pj)).sum()
    h_p = -(pm_p * np.log2(pm_p)).sum()
    h_g = -(pm_g * np.log2(pm_g)).sum()
    return float(h_joint - h_g), float(h_joint - h_p)


def measure(pred, gt) -> dict:
    p_ids, g_ids, inter = contingency(pred, gt)
    ps = np.bincount(pred.ravel().astype(np.int64))
    gs = np.bincount(gt.ravel().astype(np.int64))
    iou = inter / (ps[p_ids] + gs[g_ids] - inter)
    match = {}
    cover = {}
    for p, g, n, v in zip(p_ids, g_ids, inter, iou):
        if v >= IOU and gs[g] >= LARGE:
            match[int(g)] = int(p)
        if n >= OVER * gs[g]:
            cover[int(p)] = cover.get(int(p), 0) + 1
    out = {"gros_os": 0, "os_retrouves": 0, "os_3d_propres": 0, "changements": 0,
           "os_qui_changent": 0}
    for g, sl in enumerate(ndimage.find_objects(gt), start=1):
        if sl is None or gs[g] < LARGE:
            continue
        out["gros_os"] += 1
        a = gt[sl] == g
        seen = []
        for k in range(a.shape[0]):
            area = a[k].sum()
            if area >= 50:
                under = pred[sl][k][a[k]]
                ids, c = np.unique(under[under > 0], return_counts=True)
                if len(ids) and c.max() >= MAJ * area:
                    seen.append(int(ids[c.argmax()]))
        sw = sum(1 for x, y in zip(seen, seen[1:]) if x != y)
        out["changements"] += sw
        out["os_qui_changent"] += sw > 0
        if g in match:
            out["os_retrouves"] += 1
            p = match[g]
            out["os_3d_propres"] += sw == 0 and bool(seen) and set(seen) == {p} and cover.get(p, 0) < 2
    out["voi_split"], out["voi_merge"] = voi(pred, gt)
    return out


def oracle_identity(pred, gt):
    """Les objets dont la majorité tombe dans un même os sont réunis."""
    p_ids, g_ids, inter = contingency(pred, gt)
    ps = np.bincount(pred.ravel().astype(np.int64))
    lut = np.arange(len(ps), dtype=np.int64)
    top = len(ps)
    for p, g, n in zip(p_ids, g_ids, inter):
        if n >= 0.5 * ps[p]:
            lut[p] = top + g
    return lut[pred]


def oracle_separation(pred, gt):
    """Chaque objet qui couvre 20 % ou plus de deux os est recoupé selon le GT."""
    p_ids, g_ids, inter = contingency(pred, gt)
    gs = np.bincount(gt.ravel().astype(np.int64))
    cover = {}
    for p, g, n in zip(p_ids, g_ids, inter):
        if n >= OVER * gs[g]:
            cover[int(p)] = cover.get(int(p), 0) + 1
    out = pred.astype(np.int64).copy()
    top = int(pred.max()) + 1
    for p, c in cover.items():
        if c >= 2:
            part = (pred == p) & (gt > 0)
            out[part] = top + gt[part]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dossiers", nargs="+")
    parser.add_argument("--pred", default="pipeline.npy", help="fichier de prédiction du dossier")
    parser.add_argument("--oracles", action="store_true")
    args = parser.parse_args(argv)
    variants = {"tel quel": lambda p, g: p}
    if args.oracles:
        variants.update({
            "identité parfaite": oracle_identity,
            "séparation parfaite": oracle_separation,
            "les deux": lambda p, g: oracle_identity(oracle_separation(p, g), g)})
    rows = {}
    for d in args.dossiers:
        gt = np.load(Path(d) / "gt_plein.npy")
        pred = np.load(Path(d) / args.pred).astype(np.int64)
        for name, fn in variants.items():
            m = measure(fn(pred, gt), gt)
            r = rows.setdefault(name, {})
            for k, v in m.items():
                r[k] = r.get(k, 0) + v
    for r in rows.values():
        for k in ("voi_split", "voi_merge"):
            r[k] = round(r[k] / len(args.dossiers), 3)
    print(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
