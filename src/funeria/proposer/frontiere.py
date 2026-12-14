"""Brique 5, étape 2 : séparer les os collés le long de la frontière 3D apprise par le U-Net.

python -m funeria.proposer.frontiere --unet unet_plein_front --diag          (test du signal)
python -m funeria.proposer.frontiere --unet unet_plein_front --seuils 0.3 0.5

Le U-Net à trois sorties (`unet --frontiere`) prédit, en plus de l'os et du cœur, la frontière
entre deux os qui se touchent (dans la coupe et entre coupes voisines).
- diagnostic : dans les objets mélangés de la v7 (qui couvrent 20 % ou plus de deux os du GT
  plein), la frontière prédite sépare-t-elle les voxels où deux os du GT se touchent du reste de
  l'objet ? AUC (0,5 : hasard), comparée à celle du cœur (1 - cœur) ;
- séparation : dans chaque objet, les régions sans frontière (prob < seuil) d'au moins
  `min_seed` voxels servent de graines ; watershed sur la carte de frontière ; morceaux
  d'au moins `min_piece` voxels. Remplace la séparation par les cœurs de la v7.
Mesures avec le tableau de bord 3D (`coherence3d`) sur R1 + R2, à partir des morceaux SAM2
gardés de la v7 (fusion rejouée, aucun SAM2 relancé). R3 refusée.
"""
from __future__ import annotations
import argparse
import numpy as np
from scipy import ndimage

MIN_SEED, MIN_PIECE = 500, 3000


def split_frontier(pred, front, seuil=0.5, min_seed=MIN_SEED, min_piece=MIN_PIECE, erosion=2):
    from skimage.segmentation import watershed
    from .merge import compact
    out, top, n_split = pred.astype(np.int64).copy(), int(pred.max()), 0
    for oid, sl in enumerate(ndimage.find_objects(pred), start=1):
        if sl is None:
            continue
        mask = pred[sl] == oid
        inside = mask & (front[sl] < seuil)
        if erosion:                                # détache les régions reliées par un trou
            inside = ndimage.binary_erosion(inside, iterations=erosion)
        seeds, n = ndimage.label(inside)
        if n < 2:
            continue
        sizes = np.bincount(seeds.ravel())
        keep = sizes >= min_seed
        keep[0] = False
        if keep.sum() < 2:
            continue
        seeds = np.where(keep[seeds], seeds, 0)
        grown = watershed(front[sl], seeds, mask=mask)
        ids, counts = np.unique(grown[grown > 0], return_counts=True)
        big = ids[counts >= min_piece]
        if len(big) < 2:
            continue
        region = out[sl]
        for gid in big[1:]:
            top += 1
            region[grown == gid] = top
        n_split += 1
    return compact(out.astype(np.uint32))[0], n_split


def auc(pos, neg) -> float:
    vals = np.concatenate([pos, neg])
    ranks = np.empty(len(vals))
    ranks[np.argsort(vals, kind="mergesort")] = np.arange(1, len(vals) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def gt_contact(gt) -> np.ndarray:
    """Voxels d'un os du GT touchant un autre os (6-voisinage 3D)."""
    touch = np.zeros(gt.shape, bool)
    for axis in range(3):
        a = np.moveaxis(gt, axis, 0)
        t = np.moveaxis(touch, axis, 0)
        diff = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0)
        t[1:] |= diff
        t[:-1] |= diff
    return touch


def main(argv=None):
    from ..interactive.volumes import REGIONS, load_region
    from . import unet
    from .coherence3d import measure
    from .common import OUT_ROOT, volumes
    from .evaluate import solid_labels
    from .figures_bilan import fuse
    from .refusion import load_tracks
    from .split3d import split_objects
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--unet", default="unet_plein_front")
    parser.add_argument("--run", default="unet_p8_box_cl10_b2_unet_tracks")
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=["R1", "R2"])
    parser.add_argument("--diag", action="store_true")
    parser.add_argument("--seuils", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--erosions", nargs="+", type=int, default=[2])
    args = parser.parse_args(argv)
    model = unet.load(OUT_ROOT / "models" / f"{args.unet}.pt", "cuda")
    core_model = unet.load(OUT_ROOT / "models" / "unet_plein.pt", "cuda")
    rows = {}
    for name in args.regions:
        crop = REGIONS[name]
        region = load_region("640", crop, with_labels=True)
        solid = solid_labels(region.labels)
        region.close()
        prob = unet.predict_region(model, volumes()[0], crop)
        front = prob[2]
        core_v7 = unet.predict_region(core_model, volumes()[0], crop)[1]
        store, data = load_tracks(OUT_ROOT / name / args.run / "tracks.pkl")
        fused = fuse(store, data, (10.0, 0.3, None))
        if args.diag:
            p_ids = fused[(fused > 0) & (solid > 0)].astype(np.int64)
            g_ids = solid[(fused > 0) & (solid > 0)].astype(np.int64)
            gs = np.bincount(solid.ravel())
            pairs, inter = np.unique(p_ids * 65536 + g_ids, return_counts=True)
            cover = {}
            for key, n in zip(pairs, inter):
                if n >= 0.2 * gs[key % 65536]:
                    cover[int(key // 65536)] = cover.get(int(key // 65536), 0) + 1
            mixed = np.isin(fused, [p for p, c in cover.items() if c >= 2])
            contact = gt_contact(solid) & mixed
            rest = mixed & ~contact & (solid > 0)
            rng = np.random.default_rng(0)
            neg = np.flatnonzero(rest)
            neg = neg[rng.choice(len(neg), min(len(neg), 200000), replace=False)]
            pos = np.flatnonzero(contact)
            print(name, f"{len(pos)} voxels de contact entre os dans les objets mélangés ;",
                  "AUC frontière", round(auc(front.ravel()[pos], front.ravel()[neg]), 3),
                  "AUC 1 - cœur (v7)", round(auc(1 - core_v7.ravel()[pos], 1 - core_v7.ravel()[neg]), 3),
                  flush=True)
            continue
        variants = {"v7 (séparation par les cœurs)": split_objects(fused, core_v7, 0.3)[0],
                    "sans séparation": fused}
        base = split_objects(fused, core_v7, 0.3)[0]
        for s in args.seuils:
            for e in args.erosions:
                variants[f"frontière {s}, érosion {e}"] = split_frontier(fused, front, s, erosion=e)[0]
                variants[f"cœurs puis frontière {s}, érosion {e}"] = split_frontier(
                    base, front, s, erosion=e)[0]
        for key, pred in variants.items():
            m = measure(pred, solid)
            r = rows.setdefault(key, {})
            for k, v in m.items():
                r[k] = r.get(k, 0) + v
    if rows:
        print("| variante | os 3D propres | os retrouvés | changements | VOI split | VOI merge |")
        print("| --- | --- | --- | --- | --- | --- |")
        n = len(args.regions)
        for key, r in rows.items():
            print(f"| {key} | {r['os_3d_propres']} | {r['os_retrouves']} | {r['changements']} | "
                  f"{r['voi_split'] / n:.2f} | {r['voi_merge'] / n:.2f} |")


if __name__ == "__main__":
    main()
