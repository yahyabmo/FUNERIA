"""U-Net espacé : instances 2D sur une coupe tous les P plans -> prompts SAM2 -> fusion."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from .instances import MIN_AREA, Candidate, interior_point, unet_instances
from .merge import TrackStore, combine, compact, merge_groups, overlap_stats
from .refine import propagate_candidates


def key_slices(n: int, step: int) -> list[int]:
    """Coupes locales segmentées par l'U-Net : une tous les `step`, centrées dans la région."""
    if step < 1:
        raise ValueError("Le pas P doit être >= 1.")
    keys = list(range(min(step // 2, n - 1), n, step))
    if n - 1 - keys[-1] > step // 2:
        keys.append(n - 1)
    return keys


def slice_labels(prob: np.ndarray, fg_t=0.5, core_t=0.5, min_seed=10,
                 min_area=MIN_AREA) -> list[np.ndarray]:
    """Une image d'instances 2D par coupe, depuis les probabilités [2, K, H, W] de l'U-Net.

    Mêmes règles que `unet_instances` (graines = cœurs de fragments, puis watershed), en 2D.
    Les identifiants sont uniques sur toutes les coupes (1, 2, ... d'une coupe à la suivante).
    """
    out, offset = [], 0
    for k in range(prob.shape[1]):
        labels = unet_instances(prob[:, k], fg_t, core_t, min_seed, min_area)
        labels[labels > 0] += offset
        offset = max(offset, int(labels.max()))
        out.append(labels)
    return out


def slice_candidates(labels_by_key, keys, n: int, reach: int, with_mask=False) -> list[Candidate]:
    """Un candidat par instance et par coupe clé ; identifiant = étiquette unique (`slice_labels`).

    Chaque candidat sera propagé de `reach` coupes de part et d'autre de sa coupe clé.
    """
    out = []
    for labels, z in zip(labels_by_key, keys):
        z_range = (max(0, z - reach), min(n - 1, z + reach))
        for index, sl in enumerate(ndimage.find_objects(labels), start=1):
            if sl is None:
                continue
            y0, x0 = sl[0].start, sl[1].start
            px, py = interior_point(labels[sl] == index)
            box = np.array([x0, y0, sl[1].stop - 1, sl[0].stop - 1], np.float32)
            mask = labels == index if with_mask else None
            out.append(Candidate(index, z, box, (px + x0, py + y0), mask, z_range))
    return out


def segment(backend, frames, shape, labels_by_key, keys, mode: str, reach: int,
            merge_iou: float = 0.5, merge_contain: float | None = None, group_size: int = 24,
            log=print, links=(), progress=None, cannot=(), cache=None) -> dict:
    """Instances U-Net des coupes clés -> SAM2 (± reach coupes) -> un seul ID par os.

    `links` : paires de fragments voisins fusionnées d'office (`contact.contact_links`).
    `cannot` : paires interdites (`contact.cannot_links`). `cache` : fichier où garder les
    morceaux SAM2 pour rejouer la fusion sans SAM2 (`refusion`).
    Retourne les étiquettes fusionnées et non fusionnées (ablation), les candidats et
    {identifiant: groupe}.
    """
    cands = slice_candidates(labels_by_key, keys, shape[0], reach, with_mask=mode == "mask")
    store = TrackStore(shape)
    limits = propagate_candidates(backend, frames, cands, mode, shape[0], store.add,
                                  group_size, 0, log, progress)
    if progress is not None:
        progress({"phase": "fusion", "candidates": len(cands)})
    if cache is not None:
        import pickle
        with open(cache, "wb") as f:
            pickle.dump({"planes": dict(store.planes), "limits": limits, "links": list(links),
                         "labels_by_key": labels_by_key, "keys": keys, "shape": tuple(shape)}, f)
        log("Morceaux SAM2 gardés :", cache)
    report = {}
    group = merge_groups(limits, overlap_stats(store, limits), merge_iou, merge_contain, links,
                         cannot, report)
    log("Fusion :", report)
    return {"merged": compact(combine(store, group, shape))[0],
            "separate": compact(combine(store, {oid: oid for oid in limits}, shape))[0],
            "candidates": cands, "group": group}


def fusion_report(cands: list[Candidate], group: dict, links=()) -> dict:
    """Candidats (coupe clé, boîte, point), groupes de doublons et contacts, en JSON."""
    members = {}
    for oid, root in group.items():
        members.setdefault(root, []).append(oid)
    return {"candidates": [{"id": c.object_id, "z": c.z, "box": c.box.tolist(),
                            "point": list(c.point), "group": group[c.object_id]} for c in cands],
            "groups": {str(root): sorted(ids) for root, ids in sorted(members.items())},
            "contacts": [list(link) for link in links]}
