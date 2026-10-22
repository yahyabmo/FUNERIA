"""Validation des seules indications accessibles au modèle."""
from __future__ import annotations
import numpy as np
import tifffile
from .contracts import Episode, Prompt
from .io.json_utils import read_document
from .io.manifest import resolve_path


def load_prompts(episode: Episode) -> list[Prompt]:
    data = read_document(episode.prompts_path)
    if data.get("coordinates") != "input_tiff_pixels_xy" or data.get("schema_version") != 1:
        raise ValueError("Prompts attendus en input_tiff_pixels_xy, schema_version=1.")
    result, ids = [], set()
    for item in data.get("objects", []):
        oid = item["object_id"]
        if type(oid) is not int or not 0 < oid <= np.iinfo(np.uint32).max or oid in ids:
            raise ValueError("Identifiant d'objet invalide ou dupliqué.")
        ids.add(oid)
        if item.get("z") != episode.anchor_z:
            raise ValueError("V0.1 : tous les objets doivent être indiqués sur anchor_z.")
        origin = item.get("origin")
        if origin not in ("manual", "simulated_from_gt", "synthetic"):
            raise ValueError("Origine du prompt requise : manual/simulated_from_gt/synthetic.")
        present = [k for k in ("points", "box", "mask_path") if item.get(k) is not None]
        if not present or ("mask_path" in present and len(present) > 1):
            raise ValueError("Fournir points/boîte, ou un masque de support seul.")
        pts = labels = box = mask = None
        if "points" in present:
            pts = episode.crop.local_points(item["points"])
            labels = np.asarray(item["labels"])
            if not len(pts) or labels.shape != (len(pts),) or not np.isin(labels, [0, 1]).all():
                raise ValueError("Un label 0/1 est requis pour chaque point.")
            labels = labels.astype(np.int32)
        if "box" in present:
            box = episode.crop.local_box(item["box"])
        if "mask_path" in present:
            path = resolve_path(episode.prompts_path.parent, item["mask_path"])
            arr = np.load(path, allow_pickle=False) if path.suffix == ".npy" else tifffile.imread(path)
            if arr.shape != episode.image.shape_zyx[1:]:
                raise ValueError("Le support doit être UN plan 2D de la grille TIFF native.")
            if not np.isin(arr, [0, 1]).all():
                raise ValueError("Le masque de support doit être explicitement 0/1.")
            mask = arr[slice(*episode.crop.y), slice(*episode.crop.x)].astype(bool)
        result.append(Prompt(oid, episode.crop.local_z(item["z"]), origin, pts, labels, box, mask))
    if not result:
        raise ValueError("Au moins un objet doit être indiqué.")
    return result
