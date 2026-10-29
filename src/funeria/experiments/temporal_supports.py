"""Préparation oracle explicite des ancrages, jamais appelée par un décideur automatique."""
from ..propagation.config import normalize_protocol
from .mask_data import MaskReader
from .selection import candidates, select, support
from .supports import generate_supports


def generate_temporal_supports(context, cfg: dict) -> tuple[dict, dict]:
    protocol = normalize_protocol(cfg["protocol"])
    options = cfg["objects"]
    if not protocol["oracle"] and options["mode"] != "existing":
        raise ValueError("Les prompts dérivés de GT exigent protocol.oracle=true.")
    if protocol["initialization"] == "existing":
        return generate_supports(context, options)
    if options["mode"] == "existing":
        raise ValueError("Initialisation oracle : choisir gt_points ou gt_boxes.")
    if not context.annotation or not context.annotation.get("exhaustive"):
        raise ValueError("Initialisation oracle multi-Z : annotation exhaustive déclarée requise.")
    planes, best = {}, {}
    with MaskReader(context, options["label_policy"]) as reader:
        for z in range(*context.crop.z):
            if z in protocol["holdout_z"]:
                continue
            raw, valid, foreground = reader.plane(z)
            if not valid.all():
                raise ValueError("Initialisation oracle : région entièrement valide requise.")
            items = candidates(raw, valid & foreground, options["min_area"])
            planes[z] = {item["label"]: item for item in items}
            for item in items:
                oid = item["label"]
                if oid not in best or item["area"] > best[oid]["area"]:
                    best[oid] = {**item, "z": z}
        pool = select(list(best.values()), options)
        mode = protocol["initialization"]
        if mode == "per_object_max":
            anchors = {oid: best[oid]["z"] for oid in pool}
        else:
            relevant = [z for z, items in planes.items() if any(oid in items for oid in pool)]
            if not relevant:
                raise ValueError("Aucune coupe pertinente hors holdout.")
            z = min(relevant) if mode == "first" else max(
                relevant, key=lambda k: (sum(planes[k].get(oid, {}).get("area", 0) for oid in pool), -k))
            anchors = {oid: z for oid in pool if oid in planes[z]}
        objects = []
        for oid, z in anchors.items():
            raw, valid, _ = reader.plane(z)
            geometry = support((raw == oid) & valid, options["mode"])
            dx, dy = context.crop.x[0], context.crop.y[0]
            if "points" in geometry:
                geometry["points"] = [[x+dx, y+dy] for x, y in geometry["points"]]
            else:
                x0, y0, x1, y1 = geometry["box"]
                geometry["box"] = [x0+dx, y0+dy, x1+dx, y1+dy]
            objects.append({"object_id": oid, "z": z, "action": "initialize",
                            "origin": "simulated_from_gt", **geometry})
    meta = {"mode": mode, "oracle": True, "candidate_ids": pool, "selected_ids": list(anchors),
            "initialization_z": anchors, "source_mask": str(context.mask.path),
            "holdout_excluded_from_selection": protocol["holdout_z"],
            "note": "Identités persistantes déclarées par l'utilisateur, pas inférées du masque."}
    return {"schema_version": 2, "coordinates": "input_tiff_pixels_xy",
            "objects": objects, "generation": meta}, meta
