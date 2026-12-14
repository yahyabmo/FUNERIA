"""GT plein contre pipeline retenu : lequel est le plus lisse, lequel colle le mieux au scanner.

    .venv-napari/bin/python outils/analyse_lissage.py runs/vue/R1 runs/vue/R2

Sur les os retrouvés (un objet du pipeline à IoU 3D >= 0,5 avec un os du GT plein), on compare
le même os vu par les deux :
- lissage en Z : Dice du masque entre deux coupes voisines (1 = forme identique), part des
  passages brusques (Dice < 0,7) et clignotements (l'os disparaît 1 à 3 coupes puis revient) ;
- lissage du contour : longueur du bord / longueur du bord après un lissage gaussien (sigma 2),
  1 = déjà lisse, plus grand = dentelé ;
- collage au scanner : gradient d'intensité moyen sur le bord, rapporté au gradient moyen de
  la coupe (plus grand = le bord suit un vrai bord du scanner), et contraste entre l'anneau
  intérieur et l'anneau extérieur (2 pixels de chaque côté) ;
- écart entre les deux : Dice 3D et distance moyenne entre surfaces (voxels) ;
- changements d'identité : pour chaque gros os du GT plein, coupe par coupe, l'objet du pipeline
  qui le couvre en majorité ; on compte les changements d'objet en montant en Z (une couleur qui
  change dans la vidéo) et la part des coupes couvertes par l'objet principal.
Lissage en Z du pipeline aussi selon la position entre deux coupes clés (P = 8).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage


def matched(pred, gt):
    both = (pred > 0) & (gt > 0)
    key = pred[both].astype(np.int64) * 65536 + gt[both].astype(np.int64)
    pairs, inter = np.unique(key, return_counts=True)
    p_ids, g_ids = pairs // 65536, pairs % 65536
    ps, gs = np.bincount(pred.ravel().astype(np.int64)), np.bincount(gt.ravel().astype(np.int64))
    iou = inter / (ps[p_ids] + gs[g_ids] - inter)
    return [(int(p), int(g)) for p, g, v in zip(p_ids, g_ids, iou) if v >= 0.5 and gs[g] >= 1000]


def z_stats(mask):
    """Dice entre coupes voisines là où l'objet est présent, et clignotements."""
    area = mask.sum((1, 2))
    zs = np.nonzero(area)[0]
    dices, zpos = [], []
    for z in zs:
        if z + 1 < len(area) and area[z + 1]:
            inter = np.logical_and(mask[z], mask[z + 1]).sum()
            dices.append(2 * inter / (area[z] + area[z + 1]))
            zpos.append(z)
    present = area > 0
    flicker = 0
    if len(zs):
        inside = present[zs[0]:zs[-1] + 1]
        runs, n = ndimage.label(~inside)
        flicker = sum(1 for k in range(1, n + 1) if (runs == k).sum() <= 3)
    return dices, zpos, flicker


def edge_stats(mask2d, grad, img):
    edge = mask2d & ~ndimage.binary_erosion(mask2d)
    if edge.sum() < 10:
        return None
    smooth = ndimage.gaussian_filter(mask2d.astype(np.float32), 2) > 0.5
    edge_s = smooth & ~ndimage.binary_erosion(smooth)
    dist_in = ndimage.distance_transform_edt(mask2d)
    dist_out = ndimage.distance_transform_edt(~mask2d)
    ring_in, ring_out = (dist_in > 0) & (dist_in <= 2), (dist_out > 0) & (dist_out <= 2)
    return (edge.sum() / max(edge_s.sum(), 1), grad[edge].mean() / max(grad.mean(), 1e-6),
            img[ring_in].mean() - img[ring_out].mean())


def identity(pred, gt):
    """Par gros os du GT : changements d'objet du pipeline le long de Z, et couverture."""
    switches, covered, n_bones, with_switch = 0, [], 0, 0
    for g, sl in enumerate(ndimage.find_objects(gt), start=1):
        if sl is None:
            continue
        a = gt[sl] == g
        if a.sum() < 1000:
            continue
        n_bones += 1
        seq = []
        for k in range(a.shape[0]):
            area = a[k].sum()
            if area < 50:
                continue
            under = pred[sl][k][a[k]]
            ids, counts = np.unique(under[under > 0], return_counts=True)
            seq.append(int(ids[counts.argmax()]) if len(ids) and counts.max() >= 0.3 * area else 0)
        seen = [v for v in seq if v]
        sw = sum(1 for x, y in zip(seen, seen[1:]) if x != y)
        switches += sw
        with_switch += sw > 0
        if seen:
            main_id = max(set(seen), key=seen.count)
            covered.append(seen.count(main_id) / len(seq))
        else:
            covered.append(0.0)
    return switches, with_switch, n_bones, covered


def surface_distance(a, b):
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    if not sa.any() or not sb.any():
        return np.nan
    db = ndimage.distance_transform_edt(~sb)
    da = ndimage.distance_transform_edt(~sa)
    return (db[sa].mean() + da[sb].mean()) / 2


def analyse(folder):
    root = Path(folder)
    img = np.load(root / "scanner.npy").astype(np.float32)
    gt, pred = np.load(root / "gt_plein.npy"), np.load(root / "pipeline.npy")
    grad = np.stack([ndimage.gaussian_gradient_magnitude(s, 1.0) for s in img])
    res = {k: {"dz": [], "flick": 0, "rough": [], "edge": [], "contrast": []} for k in ("gt", "pipe")}
    mod8, dice3d, dist = {r: [] for r in range(8)}, [], []
    pairs = matched(pred, gt)
    for p, g in pairs:
        for kind, lab, lid in (("gt", gt, g), ("pipe", pred, p)):
            sl = ndimage.find_objects((lab == lid).astype(np.uint8))[0]
            sl = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in sl)
            m = lab[sl] == lid
            d, zpos, f = z_stats(m)
            res[kind]["dz"] += d
            res[kind]["flick"] += f
            if kind == "pipe":
                for dd, z in zip(d, zpos):
                    mod8[(z + sl[0].start) % 8].append(dd)
            for k in range(m.shape[0]):
                if m[k].sum() >= 200:
                    e = edge_stats(m[k], grad[sl][k], img[sl][k])
                    if e:
                        res[kind]["rough"].append(e[0])
                        res[kind]["edge"].append(e[1])
                        res[kind]["contrast"].append(e[2])
        a, b = gt == g, pred == p
        dice3d.append(2 * (a & b).sum() / (a.sum() + b.sum()))
        sl = ndimage.find_objects((a | b).astype(np.uint8))[0]
        dist.append(surface_distance(a[sl], b[sl]))
    return res, mod8, dice3d, dist, len(pairs), identity(pred, gt)


def main(folders):
    tot = {k: {"dz": [], "flick": 0, "rough": [], "edge": [], "contrast": []} for k in ("gt", "pipe")}
    mod8, dice3d, dist, n = {r: [] for r in range(8)}, [], [], 0
    ident = [0, 0, 0, []]
    for f in folders:
        r, m8, d3, ds, k, idt = analyse(f)
        n += k
        for i in range(3):
            ident[i] += idt[i]
        ident[3] += idt[3]
        dice3d += d3
        dist += ds
        for kind in r:
            for key in r[kind]:
                tot[kind][key] += r[kind][key]
        for z in m8:
            mod8[z] += m8[z]
    out = {"os_compares": n}
    for kind, name in (("gt", "GT plein"), ("pipe", "pipeline")):
        t = tot[kind]
        dz = np.array(t["dz"])
        out[name] = {"dice_entre_coupes_moyen": round(float(dz.mean()), 3),
                     "passages_brusques_%": round(100 * float((dz < 0.7).mean()), 1),
                     "clignotements": int(t["flick"]),
                     "contour_dentele": round(float(np.median(t["rough"])), 3),
                     "gradient_sur_bord": round(float(np.median(t["edge"])), 2),
                     "contraste_bord": round(float(np.median(t["contrast"])), 1)}
    out["accord"] = {"dice_3d_median": round(float(np.median(dice3d)), 3),
                     "distance_surfaces_mediane_vox": round(float(np.nanmedian(dist)), 2)}
    out["identite"] = {"gros_os_gt": ident[2], "changements_d_objet": ident[0],
                       "os_avec_au_moins_un_changement": ident[1],
                       "couverture_par_l_objet_principal_mediane": round(float(np.median(ident[3])), 3)}
    out["pipeline_dice_entre_coupes_selon_z_mod_8"] = {
        int(r): round(float(np.mean(v)), 3) for r, v in mod8.items() if v}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs/vue/R1", "runs/vue/R2"])
