"""Stratégies de prompts indépendantes du modèle et du lanceur."""
from __future__ import annotations
from copy import deepcopy
from ..io.json_utils import read_document
from ..io.manifest import resolve_path
from .mask_data import MaskReader
from .selection import candidates, select, support, negative_support


def build_support(context, raw, valid, value: int, options: dict) -> dict:
    region = (raw == value) & valid
    geometry = support(region, options["mode"])
    count = options.get("negative_points", 0)
    if count:
        ann = context.annotation
        if not ann or not (ann.get("exhaustive") or ann.get("validity")):
            raise ValueError("Points négatifs GT : annotation exhaustive ou validité explicite requise.")
        if "points" not in geometry:
            geometry.update(support(region, "gt_points"))
        geometry["points"].extend(negative_support(region, valid, count, options["negative_margin"]))
        geometry["labels"].extend([0] * count)
    dx, dy = context.crop.x[0], context.crop.y[0]
    if "points" in geometry:
        geometry["points"] = [[x + dx, y + dy] for x, y in geometry["points"]]
    if "box" in geometry:
        x0, y0, x1, y1 = geometry["box"]
        geometry["box"] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
    return geometry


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
            geometry = build_support(context, raw, valid, value, options)
            objects.append({"object_id": value, "z": context.anchor,
                            "origin": "simulated_from_gt", **geometry})
    meta = {"mode": options["mode"], "source_mask": str(context.mask.path),
            "source_z": context.anchor, "selection": options["selection"],
            "requested_count": options["count"], "count": len(chosen),
            "selected_ids": chosen, "candidates": items, "seed": options["seed"],
            "min_area": options["min_area"], "label_policy": options["label_policy"],
            "negative_points": options.get("negative_points", 0),
            "negative_margin": options.get("negative_margin", 8),
            "note": "Support simulé depuis la GT de l'ancrage seulement. Pas de détection autonome."}
    return {"schema_version": 1, "coordinates": "input_tiff_pixels_xy", "objects": objects,
            "generation": meta}, meta
