"""Séparation 3D des objets mélangés après SAM2 (brique 4, 12/12).

python -m funeria.proposer.split3d --run unet_p8_box_cl20_r34_plein --unet <modèle>.pt

Plafond mesuré par `diag_contact3d` (R1 + R2, GT plein) : recouper parfaitement les objets à
cheval sur plusieurs os ferait passer de 54 à 88 os trouvés, contre 62 pour une fusion parfaite.
SAM2 rend souvent un bon masque qui englobe deux ou trois os voisins.

Pour chaque objet final : graines = composantes 3D du cœur U-Net (> `core`) dans son masque,
d'au moins `min_seed` voxels. S'il y en a deux ou plus, watershed sur -cœur dans le masque ;
les voxels non atteints gardent l'identifiant d'origine, les morceaux trop petits
(< `min_piece`) sont rendus à leur voisin le plus présent (ici : à l'objet d'origine).
"""
from __future__ import annotations
import argparse
import itertools
import json
import numpy as np
from scipy import ndimage
from ..interactive.volumes import REGIONS, load_region
from . import unet
from .common import OUT_ROOT, volumes
from .contact import cannot_links
from .evaluate import evaluate, solid_labels
from .merge import combine, compact, merge_groups, overlap_stats
from .refusion import load_tracks


MIN_SEED, MIN_PIECE = 500, 3000      # voxels ; réglage retenu le 12/12 (plateau 0,25 à 0,4)


def split_objects(pred: np.ndarray, core: np.ndarray, core_t: float, min_seed: int = MIN_SEED,
                  min_piece: int = MIN_PIECE) -> tuple[np.ndarray, int]:
    """Étiquettes après séparation, et nombre d'objets recoupés."""
    from skimage.segmentation import watershed
    out, top, n_split = pred.astype(np.int64).copy(), int(pred.max()), 0
    for oid, sl in enumerate(ndimage.find_objects(pred), start=1):
        if sl is None:
            continue
        mask = pred[sl] == oid
        seeds, n = ndimage.label(mask & (core[sl] > core_t))
        if n < 2:
            continue
        sizes = np.bincount(seeds.ravel())
        keep = sizes >= min_seed
        keep[0] = False
        if keep.sum() < 2:
            continue
        seeds = np.where(keep[seeds], seeds, 0)
        grown = watershed(-core[sl], seeds, mask=mask)
        ids, counts = np.unique(grown[grown > 0], return_counts=True)
        big = ids[counts >= min_piece]
        if len(big) < 2:
            continue
        region = out[sl]
        for j, gid in enumerate(big[1:], start=1):   # le plus petit indice garde l'ID d'origine
            top += 1
            region[grown == gid] = top
        n_split += 1
    return compact(out.astype(np.uint32))[0], n_split


def separate(pred, prob, core_t: float, front_t: float | None = None, raccord=None):
    """Séparation 3D de la v7 par les cœurs (prob[0]), puis, si `front_t` et une carte de
    frontière (prob[1], U-Net `--frontiere`) sont donnés, le long des frontières apprises."""
    out, n = split_objects(pred, prob[0], core_t)
    if front_t is not None and len(prob) > 1:
        from .frontiere import split_frontier
        out, m = split_frontier(out, prob[1], front_t, erosion=4)
        n += m
    if raccord is not None:                       # brique 5 : raccord des relais en Z
        from .raccord import link
        out = link(out, raccord, 10)[0]
    return out, n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="unet_p8_box_cl20_r34_plein")
    parser.add_argument("--unet", default=str(OUT_ROOT / "models" / "unet_resnet34_none_plein.pt"))
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=["R1", "R2"])
    parser.add_argument("--gap", type=float, default=10)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--contain", type=float)
    parser.add_argument("--cores", nargs="+", type=float, default=[0.3, 0.5, 0.7, 0.8])
    parser.add_argument("--min-seeds", nargs="+", type=int, default=[100, 500, 2000])
    parser.add_argument("--min-pieces", nargs="+", type=int, default=[1000, 3000])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="split3d")
    args = parser.parse_args(argv)
    model = unet.load(args.unet, args.device)
    rows = []
    for name in args.regions:
        crop = REGIONS[name]
        store, data = load_tracks(OUT_ROOT / name / args.run / "tracks.pkl")
        region = load_region("640", crop, with_labels=True)
        gt = region.labels
        region.close()
        solid = solid_labels(gt)
        non_key = sorted(set(range(gt.shape[0])) - set(data["keys"]))
        cannot = cannot_links(data["labels_by_key"], data["links"], args.gap)
        group = merge_groups(data["limits"], overlap_stats(store, data["limits"]), args.iou,
                             args.contain, data["links"], cannot)
        pred = compact(combine(store, group, data["shape"]))[0]
        core = unet.predict_region(model, volumes()[0], crop, device=args.device)[1]
        base = evaluate(pred, solid, non_key)
        rows.append({"region": name, "core": None, "found": base["found_large_iou50"],
                     "split": base["gt_large_split_2plus"], "merging": base["pred_merging_2plus_gt"],
                     "objects": base["pred_objects"], "recoupes": 0})
        print(json.dumps(rows[-1]), flush=True)
        for c, s, p in itertools.product(args.cores, args.min_seeds, args.min_pieces):
            out, n_split = split_objects(pred, core, c, s, p)
            ev = evaluate(out, solid, non_key)
            rows.append({"region": name, "core": c, "min_seed": s, "min_piece": p,
                         "found": ev["found_large_iou50"], "split": ev["gt_large_split_2plus"],
                         "merging": ev["pred_merging_2plus_gt"], "objects": ev["pred_objects"],
                         "recoupes": n_split})
            print(json.dumps(rows[-1]), flush=True)
    path = OUT_ROOT / (args.out + ".json")
    path.write_text(json.dumps(rows, indent=1))
    print("Écrit :", path)


if __name__ == "__main__":
    main()
