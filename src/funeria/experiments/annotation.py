"""Préparer le schéma d'évaluation APRÈS avoir figé les prompts."""
from __future__ import annotations
from copy import deepcopy
import json
import numpy as np
from .mask_data import MaskReader


def scan_labels(context, policy: str, cache: dict) -> list[int]:
    paths = [context.mask.path]
    validity = context.annotation.get("validity") if context.annotation else None
    if validity:
        from pathlib import Path
        paths.append(Path(validity["path"]))
    signatures = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    schema = context.annotation.get("labels", {}) if context.annotation else {}
    key = json.dumps([signatures, context.crop.metadata(), policy, schema, context.mask.axes,
                      context.mask.series], sort_keys=True)
    if key in cache:
        return list(cache[key])
    values = set()
    with MaskReader(context, policy) as reader:
        for index, z in enumerate(range(*context.crop.z)):
            raw, valid, _ = reader.plane(z)
            values.update(int(x) for x in np.unique(raw[valid]))
            if index % 20 == 0:
                print(f"  Schéma d'évaluation : {index+1}/{context.crop.shape[0]} coupes", flush=True)
    cache[key] = sorted(values)
    return cache[key]


def prepare_annotation(context, cfg: dict, prompts: dict, cache: dict) -> dict | None:
    mode = cfg["evaluation"]["mode"]
    if mode == "none" or context.annotation is None:
        return None
    ann = deepcopy(context.annotation)
    ids = [obj["object_id"] for obj in prompts["objects"]]
    options = cfg["objects"]
    if options["mode"] == "existing":
        old = {int(k): v for k, v in ann.get("object_labels", {}).items()}
        if any(oid not in old for oid in ids):
            raise ValueError("Prompts existants : associer chaque object_id à ses labels GT dans le manifeste.")
        mapping = {oid: old[oid] for oid in ids}
    else:
        mapping = {oid: [oid] for oid in ids}
    if options["label_policy"] == "positive":
        values = scan_labels(context, "positive", cache)
        targets = {v for labels in mapping.values() for v in labels}
        ann["labels"] = {"foreground": sorted((set(values) | targets) - {0}),
                         "background": [0], "ignore": ann.get("labels", {}).get("ignore", [])}
    else:
        scan_labels(context, "declared", cache)  # Valide le vocabulaire avant de lancer SAM.
    ann["task"] = "foreground" if mode == "foreground" else "prompted"
    ann["object_labels"] = mapping
    # exhaustive et validity sont hérités : aucune sémantique inventée à partir de counts.
    return ann
