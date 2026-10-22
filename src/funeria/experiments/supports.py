"""Stratégies de prompts indépendantes du modèle et du lanceur."""
from __future__ import annotations
from copy import deepcopy
from ..io.json_utils import read_document
from ..io.manifest import resolve_path
from .mask_data import MaskReader
from .selection import candidates, select, support


def generate_supports(context, options: dict) -> tuple[dict, dict]:
    if options["mode"] == "existing":
        document = deepcopy(read_document(context.episode.prompts_path))
        for obj in document.get("objects", []):
            if obj.get("mask_path"):
                obj["mask_path"] = str(resolve_path(context.episode.prompts_path.parent, obj["mask_path"]))
        # Aucune réduction silencieuse : le fichier de prompts est le protocole.
        return document, {"mode": "existing", "selected_ids": [x["object_id"] for x in document["objects"]],
                          "count": len(document["objects"]), "source": str(context.episode.prompts_path),
                          "note": "objects.count/min_area/selection ne modifient pas un fichier existant."}
    with MaskReader(context, options["label_policy"]) as reader:
        raw, valid, foreground = reader.plane(context.anchor)
        items = candidates(raw, valid & foreground, options["min_area"])
        chosen = select(items, options)
        objects = []
        for value in chosen:
            geometry = support((raw == value) & valid, options["mode"])
            dx, dy = context.crop.x[0], context.crop.y[0]
            if "points" in geometry:
                geometry["points"] = [[x + dx, y + dy] for x, y in geometry["points"]]
            else:
                x0, y0, x1, y1 = geometry["box"]
                geometry["box"] = [x0+dx, y0+dy, x1+dx, y1+dy]
            objects.append({"object_id": value, "z": context.anchor,
                            "origin": "simulated_from_gt", **geometry})
    meta = {"mode": options["mode"], "source_mask": str(context.mask.path),
            "source_z": context.anchor, "selection": options["selection"],
            "requested_count": options["count"], "count": len(chosen),
            "selected_ids": chosen, "candidates": items, "seed": options["seed"],
            "min_area": options["min_area"], "label_policy": options["label_policy"],
            "note": "Support simulé depuis la GT de l'ancrage seulement. Pas de détection autonome."}
    return {"schema_version": 1, "coordinates": "input_tiff_pixels_xy", "objects": objects,
            "generation": meta}, meta
