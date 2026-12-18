"""Export léger d'un résultat du pipeline pour le regarder dans napari (outils/voir_urne.py).

python -m funeria.proposer.export_vue --region R1 --run unet_p8_box_cl10_b2_unet
python -m funeria.proposer.export_vue --full --run unet_p8_box_cl10_v7

Écrit runs/vue/<nom>/ : scanner.npy (uint8, même fenêtrage que le pipeline), pipeline.npy
(un ID par objet), gt_plein.npy, statut.npy et manques.npy (gros os du GT plein non retrouvés),
plus info.json. Statut de chaque objet, mêmes règles que `evaluate` :
1 os retrouvé (IoU >= 0,5 avec un gros os) sans déborder, 2 os retrouvé mais l'objet couvre aussi
20 % ou plus d'un autre os, 3 objet mélangé sans os retrouvé, 4 autre (morceau, faux positif).
Le GT plein d'une région est celui de l'évaluation (`solid_labels` sur la région).
Avec --full, l'urne entière : R3 et sa marge sont vidées dans tous les calques sauf le scanner
(zone réservée au chiffre final), et le statut est calculé hors R3.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from ..geometry import Crop
from ..interactive.volumes import REGIONS, ROOT, URNE, load_region
from .common import OUT_ROOT, SHAPE, expanded
from .evaluate import LARGE, overlaps, solid_labels


def missed(pred, gt) -> np.ndarray:
    """Gros os du GT non retrouvés (aucun objet à IoU >= 0,5), avec leur ID GT."""
    p_ids, g_ids, inter, iou, p_size, g_size = overlaps(pred, gt)
    best = {}
    for g, v in zip(g_ids, iou):
        best[int(g)] = max(best.get(int(g), 0.0), float(v))
    lost = [g for g, s in g_size.items() if s >= LARGE and best.get(int(g), 0.0) < 0.5]
    return np.where(np.isin(gt, lost), gt, 0).astype(np.uint16)


def kinds(pred, gt) -> np.ndarray:
    """Table objet -> statut (1 retrouvé, 2 retrouvé débordant, 3 mélangé, 4 autre)."""
    p_ids, g_ids, inter, iou, p_size, g_size = overlaps(pred, gt)
    found, cover = set(), {}
    for p, g, n, v in zip(p_ids, g_ids, inter, iou):
        if v >= 0.5 and g_size[g] >= LARGE:
            found.add(int(p))
        if n >= 0.2 * g_size[g]:
            cover[int(p)] = cover.get(int(p), 0) + 1
    lut = np.zeros(int(pred.max()) + 1, np.uint8)
    for p in p_size:
        mixed = cover.get(int(p), 0) >= 2
        lut[int(p)] = (2 if mixed else 1) if int(p) in found else (3 if mixed else 4)
    return lut


def export(name: str, crop: Crop, run_dir, hide_r3: bool, out):
    from .solid_volume import load as load_solid
    whole = crop.shape == tuple(SHAPE)
    region = load_region("640", crop, with_labels=not whole)
    scanner = np.stack([region.frames[k][..., 0] for k in range(crop.shape[0])])
    if whole:                                    # urne entière : GT plein précalculé
        sl = tuple(slice(*p) for p in (crop.z, crop.y, crop.x))
        gt = np.asarray(load_solid()[sl]).astype(np.uint16)
    else:                                        # région : le GT plein de l'évaluation
        gt = solid_labels(region.labels).astype(np.uint16)
    region.close()
    pred = np.load(run_dir / "labels.npy").astype(np.uint16)
    if hide_r3:
        box = expanded(REGIONS["R3"])
        r3 = tuple(slice(max(a - o, 0), max(b - o, 0)) for (a, b), o in
                   zip((box.z, box.y, box.x), (crop.z[0], crop.y[0], crop.x[0])))
        gt[r3] = 0
        pred[r3] = 0
    lut = kinds(pred, gt)
    out.mkdir(parents=True, exist_ok=True)
    layers = {"scanner": scanner, "pipeline": pred, "gt_plein": gt, "statut": lut[pred],
              "manques": missed(pred, gt)}
    for key, arr in layers.items():
        np.save(out / f"{key}.npy", arr)
    counts = {k: int(v) for k, v in zip(*np.unique(lut[1:], return_counts=True))}
    info = {"nom": name, "crop_zyx": [crop.z, crop.y, crop.x], "run": str(run_dir.name),
            "r3_masquee": hide_r3, "objets": int(sum(counts.values())),
            "os_retrouves_propres": counts.get(1, 0), "os_retrouves_debordants": counts.get(2, 0),
            "objets_melanges": counts.get(3, 0), "autres_objets": counts.get(4, 0),
            "gros_os_manques": int(len(np.unique(layers["manques"])) - 1)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", choices=["R1", "R2", "R3"])
    parser.add_argument("--full", action="store_true", help="urne entière (R3 masquée)")
    parser.add_argument("--run", default="unet_p8_box_cl10_b2_unet")
    parser.add_argument("--montrer-r3", action="store_true", help="urne entière sans masquer R3")
    args = parser.parse_args(argv)
    if args.full:
        name, crop = "FULL640", Crop(*[(0, s) for s in SHAPE])
    elif args.region:
        name, crop = args.region, REGIONS[args.region]
    else:
        parser.error("--region ou --full")
    export(name, crop, OUT_ROOT / name / args.run, args.full and not args.montrer_r3,
           ROOT / "runs" / "vue" / (name if not args.full else (f"urne_{URNE}" if URNE else "urne")))


if __name__ == "__main__":
    main()
