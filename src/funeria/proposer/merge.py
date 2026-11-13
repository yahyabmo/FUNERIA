"""Fusion des doublons : plusieurs ID SAM2 décrivant le même os -> un seul ID.

Deux objets sont des doublons s'ils se recouvrent fortement sur les coupes que tous deux
couvrent (même os suivi depuis deux coupes clés voisines, fragments qui s'étendent l'un sur
l'autre) ou s'ils sont liés d'office (fragments voisins d'une même coupe clé, cf. `contact`).
La fusion est transitive : l'os garde un ID sur tout Z.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy import sparse


class TrackStore:
    """Logits SAM2 par (objet, coupe), rognés à la boîte du masque positif (float16)."""

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.planes = defaultdict(dict)     # objet -> {z: (y0, x0, logits)}

    def add(self, z, ids, logits):
        for oid, logit in zip(ids, logits):
            ys, xs = np.nonzero(logit > 0)
            if len(ys):
                y0, x0 = int(ys.min()), int(xs.min())
                crop = logit[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1]
                self.planes[oid][z] = (y0, x0, crop.astype(np.float16))


def overlap_stats(store: TrackStore, limits: dict) -> dict:
    """{(a, b): (intersection, aire_a, aire_b)} cumulées sur les coupes couvertes par a ET b.

    `limits` : {objet: (z_min, z_max)} coupes sur lesquelles chaque objet a été propagé ;
    une coupe où l'autre objet est couvert mais vide pénalise donc bien le recouvrement.
    """
    n, h, w = store.shape
    row = {oid: r for r, oid in enumerate(sorted(limits))}
    area = np.zeros((len(row), n + 1), np.int64)
    by_z = defaultdict(list)
    for oid, planes in store.planes.items():
        for z, (_, _, crop) in planes.items():
            area[row[oid], z + 1] = np.count_nonzero(crop > 0)
            by_z[z].append(oid)
    cum = np.cumsum(area, axis=1)           # cum[r, z + 1] : aire cumulée jusqu'à z inclus
    inter = defaultdict(int)
    for z, active in by_z.items():
        if len(active) < 2:
            continue
        active = sorted(active)
        rows, cols = [], []
        for k, oid in enumerate(active):
            y0, x0, crop = store.planes[oid][z]
            ys, xs = np.nonzero(crop > 0)
            rows.append(np.full(len(ys), k))
            cols.append((ys + y0) * w + xs + x0)
        data = np.ones(sum(map(len, cols)), np.int32)
        member = sparse.csr_matrix((data, (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(len(active), h * w))
        both = sparse.triu(member @ member.T, k=1).tocoo()
        for a, b, v in zip(both.row, both.col, both.data):
            inter[active[a], active[b]] += int(v)
    stats = {}
    for (a, b), shared in inter.items():
        lo, hi = max(limits[a][0], limits[b][0]), min(limits[a][1], limits[b][1])
        stats[a, b] = (shared, *(int(cum[row[o], hi + 1] - cum[row[o], lo]) for o in (a, b)))
    return stats


def merge_groups(limits: dict, stats: dict, iou: float = 0.5, contain: float | None = None,
                 links=()) -> dict:
    """{objet: ID du groupe} (le plus petit ID du groupe), en unissant les paires de doublons.

    Doublon : IoU >= `iou`, ou, si `contain` est donné, part du plus petit objet incluse
    dans l'autre >= `contain` (fragment contenu dans un os plus grand). `links` : paires
    (a, b, ...) fusionnées d'office (fragments voisins d'une même coupe, cf. `contact`).
    """
    parent = {oid: oid for oid in limits}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for a, b, *_ in links:
        union(a, b)
    for (a, b), (shared, area_a, area_b) in stats.items():
        same = shared >= iou * (area_a + area_b - shared)
        if contain is not None:
            same = same or shared >= contain * min(area_a, area_b)
        if same:
            union(a, b)
    return {oid: find(oid) for oid in limits}


def combine(store: TrackStore, group: dict, shape) -> np.ndarray:
    """Étiquettes uint32 : union des masques d'un groupe ; conflit entre groupes -> logit max."""
    labels = np.zeros(shape, np.uint32)
    best = np.full(shape, -np.inf, np.float16)
    for oid, planes in store.planes.items():
        for z, (y0, x0, logit) in planes.items():
            sl = (z, slice(y0, y0 + logit.shape[0]), slice(x0, x0 + logit.shape[1]))
            better = (logit > 0) & (logit > best[sl])
            labels[sl][better] = group[oid]
            best[sl][better] = logit[better]
    return labels


def compact(labels: np.ndarray) -> tuple[np.ndarray, dict]:
    """Renumérote 1..K (0 = fond) ; retourne aussi {ancien ID: nouvel ID}."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lut = np.zeros(int(ids.max()) + 1 if len(ids) else 1, np.uint32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.uint32)
    return lut[labels], {int(i): int(lut[i]) for i in ids}
