"""Contacts entre instances U-Net voisines d'une même coupe : indice de fusion des fragments.

Un os sur-segmenté par le U-Net donne des fragments collés les uns aux autres ; deux os
distincts en contact donnent aussi des fragments voisins. Le canal « cœur » du U-Net, entraîné
à s'effondrer aux contacts entre os réels, les sépare : cœur moyen élevé sur la frontière
commune = coupure à l'intérieur d'un même os.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy import ndimage

MIN_CONTACT = 3     # paires de pixels voisins minimum ; en dessous, simple contact de coin


def contacts(labels: np.ndarray, core: np.ndarray) -> dict[tuple[int, int], tuple[int, float]]:
    """{(a, b): (longueur, cœur moyen)} pour chaque paire d'instances 2D adjacentes (a < b).

    La longueur compte les paires de pixels voisins (4-connexité) de part et d'autre de la
    frontière ; le cœur est la probabilité du U-Net moyennée sur ces pixels.
    """
    count, total = defaultdict(int), defaultdict(float)
    h, w = labels.shape
    for dy, dx in ((0, 1), (1, 0)):
        a, b = labels[:h - dy, :w - dx], labels[dy:, dx:]
        value = (core[:h - dy, :w - dx] + core[dy:, dx:]) / 2
        sel = (a != b) & (a > 0) & (b > 0)
        low, high = np.minimum(a[sel], b[sel]).astype(np.int64), np.maximum(a[sel], b[sel])
        keys, inverse = np.unique(low << 32 | high.astype(np.int64), return_inverse=True)
        sums, sizes = np.bincount(inverse, weights=value[sel]), np.bincount(inverse)
        for key, s, n in zip(keys, sums, sizes):
            pair = (int(key >> 32), int(key & 0xFFFFFFFF))
            count[pair] += int(n)
            total[pair] += float(s)
    return {pair: (n, total[pair] / n) for pair, n in count.items()}


def contact_links(labels_by_key, prob: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """(a, b, cœur) : paires d'instances voisines d'une même coupe clé à fusionner.

    `prob` : [2, K, H, W] (avant-plan, cœur) aligné sur `labels_by_key`, dont les identifiants
    sont uniques sur toutes les coupes. Seuil 0 : toute paire adjacente est fusionnée.
    """
    links = []
    for k, labels in enumerate(labels_by_key):
        for (a, b), (length, core) in sorted(contacts(labels, prob[1, k]).items()):
            if length >= MIN_CONTACT and core >= threshold:
                links.append((a, b, round(core, 3)))
    return links


def cannot_links(labels_by_key, links, min_gap: float) -> set[tuple[int, int]]:
    """Paires (a, b), a < b, déclarées os différents : instances d'une même coupe clé que le
    contact n'a pas reliées (même indirectement) et séparées d'au moins `min_gap` pixels.

    Un os courbé ou poreux peut donner plusieurs instances éloignées sur une coupe : `min_gap`
    règle la sévérité (0 : toute paire non reliée est interdite).
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, *_ in links:
        parent[find(a)] = find(b)
    out = set()
    for labels in labels_by_key:
        ids = [int(i) for i in np.unique(labels) if i]
        for i, a in enumerate(ids[:-1]):
            others = ids[i + 1:]
            gaps = ndimage.minimum(ndimage.distance_transform_edt(labels != a), labels, others)
            for b, gap in zip(others, np.atleast_1d(gaps)):
                if gap >= min_gap and find(a) != find(b):
                    out.add((a, b))
    return out
