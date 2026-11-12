"""Sélection déterministe depuis UN plan de support, jamais depuis les coupes query."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import distance_transform_edt


def candidates(raw: np.ndarray, valid_foreground: np.ndarray, min_area: int) -> list[dict]:
    values, counts = np.unique(raw[valid_foreground], return_counts=True)
    result = []
    for value, area in zip(values, counts):
        if area < min_area:
            continue
        ys, xs = np.nonzero((raw == value) & valid_foreground)
        # Le centre sert au choix spatial, PAS comme point SAM : il peut être hors objet.
        result.append({"label": int(value), "area": int(area),
                       "center_yx": [float(ys.mean() / raw.shape[0]), float(xs.mean() / raw.shape[1])]})
    return result


def select(items: list[dict], options: dict) -> list[int]:
    by_id = {r["label"]: r for r in items}
    ids = sorted(by_id)
    method, count = options["selection"], options["count"]
    if method == "ids":
        selected = options["ids"]
        if (not isinstance(selected, list) or not selected or any(type(x) is not int for x in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("selection=ids exige objects.ids : liste non vide d'identifiants distincts.")
        missing = set(selected) - set(ids)
        if missing:
            raise ValueError(f"Labels absents, invalides ou sous min_area à l'ancrage : {sorted(missing)}")
        if count is not None and count != len(selected):
            raise ValueError("Avec selection=ids, count doit être null ou égal au nombre d'ids.")
        return list(selected)
    if options["ids"] is not None:
        raise ValueError("objects.ids ne s'utilise qu'avec selection=ids.")
    if not ids:
        raise ValueError("Aucun objet admissible à l'ancrage : changer région, ancrage ou min_area.")
    if count is not None and options["require_count"] and len(ids) < count:
        raise ValueError(f"Seulement {len(ids)} objets admissibles, {count} exigés.")
    wanted = len(ids) if count is None else min(count, len(ids))
    if method == "largest":
        order = sorted(ids, key=lambda i: (-by_id[i]["area"], i))
    elif method == "random":
        order = np.random.default_rng(options["seed"]).permutation(ids).tolist()
    else:
        order = [max(ids, key=lambda i: (by_id[i]["area"], -i))]
        centers = {i: np.asarray(by_id[i]["center_yx"]) for i in ids}
        while len(order) < wanted:
            other = [i for i in ids if i not in order]
            order.append(max(other, key=lambda i: (
                min(float(np.sum((centers[i] - centers[j]) ** 2)) for j in order), -i)))
    return order[:wanted]


def support(region: np.ndarray, kind: str) -> dict:
    ys, xs = np.nonzero(region)
    if not len(ys):
        raise ValueError("Objet de support vide.")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    if kind == "gt_boxes":
        if x0 == x1 or y0 == y1:
            raise ValueError("Boîte dégénérée : utiliser gt_points pour ce label fin.")
        return {"box": [x0, y0, x1, y1]}
    small = region[y0:y1+1, x0:x1+1]
    distances = distance_transform_edt(np.pad(small, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(distances.argmax()), small.shape)
    return {"points": [[x0 + int(x), y0 + int(y)]], "labels": [1]}


def negative_support(region: np.ndarray, valid: np.ndarray, count: int, margin: int) -> list[list[int]]:
    distance = distance_transform_edt(~region)
    candidates_yx = np.argwhere(valid & (distance >= margin) & (distance < margin + 1))
    if len(candidates_yx) < count:
        raise ValueError(f"Seulement {len(candidates_yx)} points négatifs valides à distance {margin}, "
                         f"{count} demandés. Adapter la marge ou le crop.")
    selected = []
    distances = np.full(len(candidates_yx), np.inf)
    index = 0
    for _ in range(count):
        y, x = candidates_yx[index]
        selected.append([int(x), int(y)])
        distances = np.minimum(distances, ((candidates_yx - candidates_yx[index]) ** 2).sum(axis=1))
        index = int(distances.argmax())
    return selected
