"""Qualité des prompts sur les coupes clés, sans SAM2 (option D : de meilleures boîtes).

python -m funeria.proposer.diag_prompts --models unet_resnet34_none [unet_resnet34_none_plein]

Le plafond de SAM2 avec des boîtes GT parfaites est haut (112 os sur 134 contre le GT plein,
R1 + R2) : l'écart avec le pipeline vient des boîtes. Ici, sur les coupes clés de R1 et R2
(P = 8), chaque os GT plein d'au moins MIN_AREA pixels dans la coupe est :
- bien_boite : une instance U-Net a une boîte d'IoU >= 0,7 avec la boîte de l'os (prompt utile) ;
- coupe      : aucune bonne boîte, mais >= 2 instances tombent en majorité sur lui ;
- melange    : sa meilleure instance couvre aussi >= 20 % d'un autre os ;
- rate       : rien de tout ça.
Une grille de seuils (fg, cœur) est balayée sur les mêmes probabilités. R3 refusée.
"""
from __future__ import annotations
import argparse
import json
import itertools
import numpy as np
from scipy import ndimage
from ..interactive.volumes import REGIONS
from . import unet
from .common import OUT_ROOT, volumes
from .contact import contact_links
from .diag_fusion import majority
from .hierarchy import merge_keys
from .stride import key_slices, slice_labels

MIN_AREA = 200
GOOD_BOX = 0.7


def boxes(labels: np.ndarray) -> dict[int, tuple]:
    out = {}
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is not None:
            out[i] = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)
    return out


def box_iou(a, b) -> float:
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def split_parts(gt: np.ndarray) -> np.ndarray:
    """Chaque partie connexe d'un os sur la coupe devient un objet (un prompt SAM2 par partie)."""
    out, offset = np.zeros(gt.shape, np.int64), 0
    for g, sl in enumerate(ndimage.find_objects(gt), start=1):
        if sl is None:
            continue
        parts, n = ndimage.label(gt[sl] == g)
        out[sl][parts > 0] = parts[parts > 0] + offset
        offset += n
    return out


def slice_audit(inst: np.ndarray, gt: np.ndarray) -> dict:
    sizes = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    bones = [int(g) for g, s in sizes.items() if s >= MIN_AREA]
    gt_boxes, in_boxes = boxes(gt), boxes(inst)
    owner = majority(inst, gt)
    # couverture de chaque os par chaque instance
    sel = (inst > 0) & (gt > 0)
    pairs, inter = np.unique(inst[sel].astype(np.int64) * 65536 + gt[sel], return_counts=True)
    cover = {}
    for key, n in zip(pairs, inter):
        cover.setdefault(int(key // 65536), {})[int(key % 65536)] = int(n)
    out = {"bien_boite": 0, "coupe": 0, "melange": 0, "rate": 0,
           "rate_invisible": 0, "rate_boite_partielle": 0, "os_en_plusieurs_parties": 0,
           "coupe_os_en_plusieurs_parties": 0}
    fg_cover = {}
    for c in cover.values():
        for h, n in c.items():
            fg_cover[h] = fg_cover.get(h, 0) + n
    for g in bones:
        sl = ndimage.find_objects((gt == g).astype(np.uint8))[0]
        parts = ndimage.label(gt[sl] == g)[1]
        out["os_en_plusieurs_parties"] += parts >= 2
        best = max((box_iou(gt_boxes[g], b) for b in in_boxes.values()), default=0)
        if best >= GOOD_BOX:
            out["bien_boite"] += 1
            continue
        mine = [p for p, o in owner.items() if o == g]
        if len(mine) >= 2:
            out["coupe"] += 1
            out["coupe_os_en_plusieurs_parties"] += parts >= 2
            continue
        touching = [p for p, c in cover.items() if c.get(g, 0) > 0]
        if touching:
            p = max(touching, key=lambda q: cover[q][g])
            others = [h for h, n in cover[p].items() if h != g and n >= 0.2 * sizes.get(h, 1)]
            if others:
                out["melange"] += 1
                continue
        out["rate"] += 1
        if fg_cover.get(g, 0) < 0.3 * sizes[g]:
            out["rate_invisible"] += 1
        elif best >= 0.4:
            out["rate_boite_partielle"] += 1
    out["os"] = len(bones)
    return out


def group_contacts(labels_by_key, prob, threshold):
    """Réunit les instances d'une coupe reliées par le contact (une boîte par groupe)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in contact_links(labels_by_key, prob, threshold):
        parent[find(a)] = find(b)
    out = []
    for labels in labels_by_key:
        lut = np.arange(int(labels.max()) + 1)
        for i in np.unique(labels[labels > 0]):
            lut[i] = find(int(i))
        out.append(lut[labels])
    return out


def main(argv=None):
    from .solid_volume import load as load_solid
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["unet_resnet34_none"])
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=["R1", "R2"])
    parser.add_argument("--fg", nargs="+", type=float, default=[0.3, 0.5])
    parser.add_argument("--core", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5, 0.6])
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--contacts", nargs="+", type=float, default=[2.0],
                        help="seuil de contact pour regrouper les instances (> 1 : aucun regroupement)")
    parser.add_argument("--hier", nargs="+", type=float, default=[],
                        help="seuils de fusion hiérarchique (hierarchy.py), essayés en plus")
    parser.add_argument("--hier-rel", nargs="+", type=float, default=[],
                        help="seuils de fusion hiérarchique relative (creux / cœur des morceaux)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parts", action="store_true",
                        help="juge chaque partie connexe d'un os séparément (un prompt par partie)")
    parser.add_argument("--out", default="diag_prompts")
    args = parser.parse_args(argv)
    solid = load_solid()
    rows = []
    for name in args.models:
        model = unet.load(OUT_ROOT / "models" / f"{name}.pt", args.device)
        probs = {}
        for region in args.regions:
            crop = REGIONS[region]
            keys = key_slices(crop.shape[0], args.step)
            prob = unet.predict_region(model, volumes()[0], crop, device=args.device,
                                       zs=[crop.z[0] + k for k in keys])
            gts = [np.asarray(solid[crop.z[0] + k, slice(*crop.y), slice(*crop.x)]) for k in keys]
            probs[region] = (prob, gts)
        fusions = [("contact", c) for c in args.contacts] + [("hier", h) for h in args.hier] + [
            ("hier_rel", h) for h in args.hier_rel]
        for fg, core, (mode, ct) in itertools.product(args.fg, args.core, fusions):
            total = {}
            n_inst = 0
            for region, (prob, gts) in probs.items():
                labels = slice_labels(prob, fg, core)
                if mode.startswith("hier"):
                    labels = merge_keys(labels, prob, ct, relative=mode == "hier_rel")
                elif ct <= 1:
                    labels = group_contacts(labels, prob, ct)
                for inst, gt in zip(labels, gts):
                    if args.parts:
                        gt = split_parts(gt)
                    n_inst += int(np.unique(inst).size - 1)
                    for k, v in slice_audit(inst, gt).items():
                        total[k] = total.get(k, 0) + int(v)
            row = {"modele": name, "fg": fg, "coeur": core, "fusion": mode, "contact": ct, "instances": n_inst, **total,
                   "part_bien_boite": total["bien_boite"] / max(total["os"], 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model
    path = OUT_ROOT / (args.out + ".json")
    path.write_text(json.dumps(rows, indent=1))
    print("Écrit :", path)


if __name__ == "__main__":
    main()
