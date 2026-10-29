"""Choisir des demandes sans GT ; consulter l'annotateur seulement après ce choix."""
from contextlib import ExitStack
import numpy as np
from ..contracts import Prompt
from ..io.json_utils import read_document
from ..io.manifest import volume_spec
from ..io.tiff import TiffVolume
from ..labels import LabelSchema
from .diagnostics import geometry


def eligible_requests(initial, depth, cfg, offset):
    pairs = []
    for oid, prompt in initial.items():
        for z in range(depth):
            if z == prompt.z or z+offset in cfg["holdout_z"]:
                continue
            if cfg["direction"] == "forward" and z < prompt.z:
                continue
            if cfg["direction"] == "backward" and z > prompt.z:
                continue
            pairs.append((oid, z))
    return sorted(pairs, key=lambda p: (p[1], p[0]))


def select_requests(eligible, initial, cfg, scores=None, ids=(), threshold=0., cycles=()):
    policy, budget = cfg["corrections"], cfg["budget"]
    candidates = list(eligible)
    if policy == "none":
        return []
    if policy == "periodic":
        candidates = [p for p in candidates if abs(p[1]-initial[p[0]].z) % cfg["period"] == 0]
    elif policy == "random":
        order = np.random.default_rng(cfg["seed"]).permutation(len(candidates))
        candidates = [candidates[i] for i in order]
    elif policy == "adaptive_area":
        if scores is None:
            raise ValueError("adaptive_area exige les prédictions pilotes.")
        def priority(pair):
            oid, z = pair
            previous = z-1 if z > initial[oid].z else z+1
            i = ids.index(oid)
            return geometry(scores[i, previous] > threshold, scores[i, z] > threshold)["area_change"]
        candidates.sort(key=lambda p: (-priority(p), p[1], p[0]))
    else:
        priorities = {(r["object_id"], r["start"]): 1-r["dice"] if r["dice"] is not None else 1.
                      for r in cycles}
        candidates = [p for p in candidates if p in priorities]
        candidates.sort(key=lambda p: (-priorities[p], p[1], p[0]))
    if len(candidates) < budget:
        raise ValueError(f"Budget de {budget} demandes impossible : {len(candidates)} candidats pour {policy}.")
    return sorted(candidates[:budget], key=lambda p: (p[1], p[0]))


def annotation_responses(episode, requests, cfg):
    """Retourner une boîte ou une non-visibilité annotée ; jamais inférer une nouvelle identité."""
    prompts, records = [], []
    with ExitStack() as stack:
        if cfg["oracle"]:
            ann = episode.annotation
            if not ann or not ann["exhaustive"] or not cfg["persistent_instances"]:
                raise ValueError("Réponses oracle : annotation exhaustive d'instances requise.")
            reader = stack.enter_context(TiffVolume(volume_spec(ann, episode.manifest_path.parent)))
            if reader.shape != episode.image.shape_zyx:
                raise ValueError("Réponse oracle : grille image/annotation différente.")
            valid_reader = stack.enter_context(TiffVolume(volume_spec(
                ann["validity"], episode.manifest_path.parent))) if ann.get("validity") else None
            if valid_reader and valid_reader.shape != reader.shape:
                raise ValueError("Réponse oracle : grille de validité différente.")
            schema = LabelSchema.from_dict(ann["labels"])
            mapping = {int(k): v for k, v in ann.get("object_labels", {}).items()}
        else:
            data = read_document(cfg["responses"])
            if data.get("schema_version") != 1 or data.get("coordinates") != "input_tiff_pixels_xy":
                raise ValueError("Réponses humaines : schema_version=1, input_tiff_pixels_xy requis.")
            items = data["responses"]
            answers = {(r["object_id"], r["z"]): r for r in items}
            if len(answers) != len(items):
                raise ValueError("Réponses humaines dupliquées.")
        for oid, local_z in requests:
            z = local_z + episode.crop.z[0]
            box = None
            if cfg["oracle"]:
                if oid not in mapping or len(mapping[oid]) != 1:
                    raise ValueError("Réponse par instance : correspondance unique object_labels requise.")
                raw = reader.plane(z, episode.crop)
                valid = valid_reader.plane(z, episode.crop) if valid_reader else None
                if valid is not None and not np.isin(valid, [0, 1]).all():
                    raise ValueError("Validité oracle non binaire.")
                _, known = schema.decode(raw, None if valid is None else valid.astype(bool))
                if not known.all():
                    raise ValueError("Réponse oracle : plan partiellement inconnu.")
                ys, xs = np.nonzero(raw == mapping[oid][0])
                status = "not_visible" if not len(xs) else "box"
                if len(xs):
                    if xs.min() == xs.max() or ys.min() == ys.max():
                        status = "unboxable"
                    else:
                        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
            else:
                if (oid, z) not in answers:
                    raise ValueError(f"Réponse humaine manquante : objet {oid}, Z={z}.")
                answer = answers[oid, z]
                status = answer["status"]
                if status not in ("box", "not_visible", "unboxable"):
                    raise ValueError("Statut de réponse inconnu.")
                if status == "box":
                    box = episode.crop.local_box(answer["box"])
            record = {"object_id": oid, "z": z, "action": "correct", "status": status,
                      "origin": "simulated_from_gt" if cfg["oracle"] else "manual", "request_cost": 1,
                      "box_xy_global": None}
            if box is not None:
                dx, dy = episode.crop.x[0], episode.crop.y[0]
                record["box_xy_global"] = (box + [dx, dy, dx, dy]).tolist()
                prompts.append(Prompt(oid, local_z, record["origin"], box=box, action="correct"))
            records.append(record)
    return prompts, records
