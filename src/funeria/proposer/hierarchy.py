"""Fusion hiérarchique des instances 2D d'une coupe clé (piste de l'encadrant, 11/12).

On part d'une sur-segmentation (beaucoup de graines de cœur) et on recolle les morceaux par
clustering agglomératif sur le graphe de contact : à chaque étape, la paire voisine dont la
frontière commune a le cœur U-Net moyen le plus élevé est fusionnée, puis les frontières de
la nouvelle région avec ses voisines sont recalculées (somme des frontières des deux
morceaux). Arrêt quand la meilleure frontière passe sous `threshold`.

Différence avec `contact.contact_links` + union-find (lien simple) : une chaîne de petits
contacts forts ne suffit plus à réunir deux grands morceaux ; c'est toute leur frontière
commune qui décide (lien moyen pondéré par la longueur).

`relative=True` : la frontière est jugée par rapport au cœur des deux morceaux (cœur moyen
de la frontière / plus petit cœur moyen des deux régions). Le watershed place toujours ses
frontières dans les creux du cœur, donc le critère absolu est bas partout ; un contact entre
deux os donne un creux profond (rapport faible), une coupure dans un même os un creux peu
marqué (rapport proche de 1).
"""
from __future__ import annotations
import heapq
from collections import defaultdict
import numpy as np
from .contact import MIN_CONTACT, contacts


def merge_slice(labels: np.ndarray, core: np.ndarray, threshold: float,
                min_contact: int = MIN_CONTACT, relative: bool = False) -> np.ndarray:
    """Étiquettes 2D après fusion agglomérative (identifiants d'origine, le plus petit gardé)."""
    edges = defaultdict(dict)                   # a -> {b: [longueur, somme du cœur]}
    for (a, b), (n, mean) in contacts(labels, core).items():
        edges[a][b] = edges[b][a] = [n, n * mean]
    flat = labels.ravel().astype(np.int64)
    area = np.bincount(flat).astype(np.float64)
    mass = np.bincount(flat, weights=core.ravel().astype(np.float64))

    def score(a, b, n, s):
        if not relative:
            return s / n
        inside = min(mass[a] / area[a], mass[b] / area[b])
        return (s / n) / max(inside, 1e-6)

    heap = [(-score(a, b, n, s), a, b) for a in edges for b, (n, s) in edges[a].items()
            if a < b and n >= min_contact]
    heapq.heapify(heap)
    parent = {}
    while heap:
        neg, a, b = heapq.heappop(heap)
        if a in parent or b in parent or b not in edges[a]:
            continue
        n, s = edges[a][b]
        if n < min_contact or abs(-neg - score(a, b, n, s)) > 1e-9:
            continue                            # entrée périmée
        if -neg < threshold:
            break
        keep, drop = min(a, b), max(a, b)
        parent[drop] = keep
        area[keep] += area[drop]
        mass[keep] += mass[drop]
        for c, (nc, sc) in edges.pop(drop).items():
            edges[c].pop(drop, None)
            if c == keep:
                continue
            cur = edges[keep].setdefault(c, [0, 0.0])
            cur[0] += nc
            cur[1] += sc
            edges[c][keep] = cur
        edges[keep].pop(drop, None)
        for c, (nc, sc) in edges[keep].items():
            if nc >= min_contact:
                heapq.heappush(heap, (-score(keep, c, nc, sc), min(keep, c), max(keep, c)))

    def root(x):
        while x in parent:
            x = parent[x]
        return x

    lut = np.arange(int(labels.max()) + 1, dtype=labels.dtype)
    for x in parent:
        lut[x] = root(x)
    return lut[labels]


def merge_keys(labels_by_key, prob: np.ndarray, threshold: float,
               relative: bool = False) -> list[np.ndarray]:
    """`merge_slice` sur chaque coupe clé ; `prob` [2, K, H, W] aligné sur `labels_by_key`."""
    return [merge_slice(labels, prob[1, k], threshold, relative=relative)
            for k, labels in enumerate(labels_by_key)]
