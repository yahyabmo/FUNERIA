"""Sorties des proposeurs -> instances 3D -> un prompt par instance (coupe d'ancrage)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

MIN_AREA = 50          # même seuil d'admissibilité que les runs guidés


@dataclass
class Candidate:
    object_id: int
    z: int                       # coupe d'ancrage (locale)
    box: np.ndarray              # [x0, y0, x1, y1] locaux, inclusifs
    point: tuple[float, float]   # (x, y) intérieur
    mask: np.ndarray | None      # section 2D (masque grossier), None pour le détecteur
    z_range: tuple[int, int]     # étendue Z proposée (incluse)
    score: float = 1.0


def interior_point(mask: np.ndarray) -> tuple[float, float]:
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return float(x), float(y)


def unet_instances(prob: np.ndarray, fg_t=0.5, core_t=0.5, min_seed=30, min_voxels=200) -> np.ndarray:
    """Graines = cœurs de fragments (composantes 3D), puis watershed sur -cœur dans l'os prédit."""
    from skimage.segmentation import watershed
    fg = prob[0] > fg_t
    seeds, _ = ndimage.label(fg & (prob[1] > core_t))
    sizes = np.bincount(seeds.ravel())
    small = sizes < min_seed
    small[0] = False
    seeds[small[seeds]] = 0
    grown = watershed(-prob[1], seeds, mask=fg)
    sizes = np.bincount(grown.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    grown[~keep[grown]] = 0
    _, inverse = np.unique(grown, return_inverse=True)   # renumérotation compacte, 0 conservé
    return inverse.reshape(grown.shape).astype(np.uint32)


def candidates_from_labels(labels: np.ndarray, holdout: set[int], with_mask=True) -> list[Candidate]:
    """Ancrage = plus grande section hors coupes holdout (règle des runs guidés)."""
    out = []
    for index, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        sub = labels[sl] == index
        areas = sub.sum((1, 2))
        zs = np.arange(sl[0].start, sl[0].stop)
        allowed = np.array([z not in holdout for z in zs]) & (areas >= MIN_AREA)
        if not allowed.any():
            continue
        k = int(np.argmax(np.where(allowed, areas, -1)))
        section = np.zeros(labels.shape[1:], bool)
        section[sl[1], sl[2]] = sub[k]
        ys, xs = np.nonzero(section)
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
        out.append(Candidate(index, int(zs[k]), box, interior_point(section),
                             section if with_mask else None, (int(zs[0]), int(zs[-1]))))
    return out


def link_detections(dets: list[tuple], n_z: int, iou_t=0.3, max_gap=2, min_len=3) -> list[list]:
    """Chaînage glouton des boîtes 2D en pistes Z par IoU."""
    by_z = [[] for _ in range(n_z)]
    for z, box, score in dets:
        by_z[z].append((box, score))
    tracks, active = [], []
    for z in range(n_z):
        free = list(range(len(by_z[z])))
        pairs = sorted(((box_iou(t[-1][1], by_z[z][j][0]), ti, j) for ti, t in enumerate(active)
                        for j in free if z - t[-1][0] <= max_gap), reverse=True)
        used_t, used_d = set(), set()
        for iou, ti, j in pairs:
            if iou < iou_t or ti in used_t or j in used_d:
                continue
            active[ti].append((z, *by_z[z][j]))
            used_t.add(ti)
            used_d.add(j)
        for j in free:
            if j not in used_d:
                active.append([(z, *by_z[z][j])])
        still = []
        for t in active:
            (still if z - t[-1][0] < max_gap else tracks).append(t)
        active = still
    tracks.extend(active)
    return [t for t in tracks if len(t) >= min_len]


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return inter / (area(a) + area(b) - inter)


def candidates_from_tracks(tracks, image: np.ndarray, holdout: set[int]) -> list[Candidate]:
    """Ancrage = boîte de score × aire maximal hors holdout ; point = cœur de la partie dense."""
    out = []
    for oid, track in enumerate(tracks, start=1):
        options = [d for d in track if d[0] not in holdout] or track
        z, box, score = max(options, key=lambda d: d[2] * (d[1][2] - d[1][0]) * (d[1][3] - d[1][1]))
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        patch = image[z, y0:y1 + 1, x0:x1 + 1]
        try:
            dense = patch > threshold_otsu(patch)
        except ValueError:
            dense = np.ones(patch.shape, bool)
        px, py = interior_point(dense if dense.any() else np.ones(patch.shape, bool))
        out.append(Candidate(oid, int(z), np.asarray(box, np.float32), (px + x0, py + y0), None,
                             (int(track[0][0]), int(track[-1][0])), float(score)))
    return out
