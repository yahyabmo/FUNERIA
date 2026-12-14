"""Raccord par suivi en Z : un même os ne doit pas changer d'objet d'une coupe à la suivante.

python -m funeria.proposer.raccord --run unet_p8_box_cl10_b2_unet --seuils 0.3 0.5 0.7

Constat (outils/analyse_lissage.py, R1 + R2) : 54 gros os sur 134 changent d'objet au moins
une fois en Z, et ces changements se concentrent sur les coupes clés, là où SAM2 démarre une
nouvelle copie que la fusion n'a pas recollée.

Relais entre deux coupes voisines z et z+1 : la part de l'objet a (coupe z) recouverte par
l'objet b (coupe z+1) et la part de b recouverte par a sont toutes deux >= `seuil`. Les relais
sont unis du plus sûr au moins sûr. Garde : deux objets vus séparés (au moins `ecart` pixels)
sur une même coupe sont deux os différents, ils ne sont jamais réunis.
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
import numpy as np
from scipy import ndimage


def relays(labels: np.ndarray, trou: int = 0) -> dict:
    """{(a, b): meilleur score de relais} entre objets différents de coupes voisines.

    Avec `trou` = k, aussi entre la dernière coupe d'un objet et la première d'un autre qui
    démarre 2 à k + 1 coupes plus loin (l'os n'est couvert par rien entre les deux).
    """
    best = defaultdict(float)
    zr = {}
    for z in range(labels.shape[0]):
        for oid in np.unique(labels[z]):
            if oid:
                lo, hi = zr.get(int(oid), (z, z))
                zr[int(oid)] = (min(lo, z), max(hi, z))
    for z in range(labels.shape[0] - 1):
        for d in range(1, trou + 2):
            if z + d >= labels.shape[0]:
                break
            a, b = labels[z].ravel().astype(np.int64), labels[z + d].ravel().astype(np.int64)
            area_a, area_b = np.bincount(a), np.bincount(b)
            sel = (a > 0) & (b > 0) & (a != b)
            if not sel.any():
                continue
            pairs, inter = np.unique(a[sel] << 32 | b[sel], return_counts=True)
            for key, n in zip(pairs, inter):
                pa, pb = int(key >> 32), int(key & 0xFFFFFFFF)
                if d > 1 and not (zr[pa][1] == z and zr[pb][0] == z + d):
                    continue
                score = min(n / area_a[pa], n / area_b[pb])
                pair = (min(pa, pb), max(pa, pb))
                best[pair] = max(best[pair], float(score))
    return best


class Apart:
    """Les objets a et b sont-ils vus séparés (>= ecart pixels) sur une même coupe ?"""

    def __init__(self, labels, ecart):
        self.labels, self.ecart, self.cache = labels, ecart, {}
        self.boxes = {}
        for z in range(labels.shape[0]):
            for oid, sl in enumerate(ndimage.find_objects(labels[z]), start=1):
                if sl is not None:
                    self.boxes.setdefault(oid, {})[z] = sl

    def __call__(self, a, b) -> bool:
        key = (min(a, b), max(a, b))
        if key not in self.cache:
            self.cache[key] = self._apart(*key)
        return self.cache[key]

    def _apart(self, a, b) -> bool:
        for z in set(self.boxes.get(a, {})) & set(self.boxes.get(b, {})):
            sa, sb = self.boxes[a][z], self.boxes[b][z]
            y0, y1 = min(sa[0].start, sb[0].start), max(sa[0].stop, sb[0].stop)
            x0, x1 = min(sa[1].start, sb[1].start), max(sa[1].stop, sb[1].stop)
            plane = self.labels[z, y0:y1, x0:x1]
            dist = ndimage.distance_transform_edt(plane != a)
            if dist[plane == b].min() >= self.ecart:
                return True
        return False


def link(labels: np.ndarray, seuil: float = 0.5, ecart: float = 10,
         trou: int = 0) -> tuple[np.ndarray, int]:
    """Étiquettes après raccord, et nombre de réunions faites."""
    apart = Apart(labels, ecart)
    parent, members = {}, defaultdict(set)

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    done = 0
    for (a, b), score in sorted(relays(labels, trou).items(), key=lambda kv: -kv[1]):
        if score < seuil:
            break
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        ga, gb = members[ra] | {ra}, members[rb] | {rb}
        if any(apart(x, y) for x in ga for y in gb):
            continue
        keep, drop = min(ra, rb), max(ra, rb)
        parent[drop] = keep
        members[keep] = ga | gb
        members.pop(drop, None)
        done += 1
    lut = np.arange(int(labels.max()) + 1, dtype=np.uint32)
    for x in list(parent):
        lut[x] = find(x)
    return lut[labels], done


def switches(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int]:
    """Changements d'objet le long de Z sur les gros os du GT, et os concernés."""
    total = touched = 0
    for g, sl in enumerate(ndimage.find_objects(gt), start=1):
        if sl is None:
            continue
        a = gt[sl] == g
        if a.sum() < 1000:
            continue
        seen = []
        for k in range(a.shape[0]):
            area = a[k].sum()
            if area >= 50:
                under = pred[sl][k][a[k]]
                ids, counts = np.unique(under[under > 0], return_counts=True)
                if len(ids) and counts.max() >= 0.3 * area:
                    seen.append(int(ids[counts.argmax()]))
        n = sum(1 for x, y in zip(seen, seen[1:]) if x != y)
        total += n
        touched += n > 0
    return total, touched


def main(argv=None):
    from ..interactive.volumes import REGIONS, load_region
    from .common import OUT_ROOT
    from .evaluate import evaluate, solid_labels
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="unet_p8_box_cl10_b2_unet")
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=["R1", "R2"])
    parser.add_argument("--seuils", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--ecart", type=float, default=10)
    args = parser.parse_args(argv)
    rows = {}
    for name in args.regions:
        region = load_region("640", REGIONS[name], with_labels=True)
        solid = solid_labels(region.labels)
        region.close()
        folder = OUT_ROOT / name / args.run
        keys = json.loads((folder / "result.json").read_text())["key_indices"]
        non_key = sorted(set(range(solid.shape[0])) - set(keys))
        pred = np.load(folder / "labels.npy").astype(np.uint32)
        for seuil in [None] + args.seuils:
            out, n = (pred, 0) if seuil is None else link(pred, seuil, args.ecart)
            ev = evaluate(out, solid, non_key)
            sw = switches(out, solid)
            r = rows.setdefault(seuil, [0, 0, 0, 0, 0, 0])
            for i, v in enumerate((ev["found_large_iou50"], ev["gt_large_split_2plus"],
                                   ev["pred_merging_2plus_gt"], sw[0], sw[1], n)):
                r[i] += v
    print("| raccord | os trouvés | coupés | mélangés | changements d'objet | os qui changent | réunions |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for seuil, r in rows.items():
        print(f"| {'aucun' if seuil is None else seuil} | " + " | ".join(str(v) for v in r) + " |")


if __name__ == "__main__":
    main()
