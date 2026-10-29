"""Évaluation après inférence : aucune annotation complète n'entre dans un backend."""
from __future__ import annotations
import csv
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from .contracts import Episode
from .io.json_utils import read_document, write_json
from .io.manifest import volume_spec
from .io.tiff import TiffVolume
from .labels import LabelSchema
from .metrics import Counts, confusion


def evaluate_saved(episode: Episode, predictions: Path, output: Path) -> dict:
    if episode.annotation is None:
        result = {"status": "not_evaluated", "reason": "no_annotation"}
        write_json(output / "metrics_3d.json", result)
        return result
    meta = read_document(predictions / "metadata.json")
    if not meta.get("complete") or meta["episode_id"] != episode.episode_id:
        raise ValueError("Les prédictions ne correspondent pas à cet épisode complet.")
    if meta["volume_id"] != episode.volume_id or meta["crop_bounds"] != {
            a: list(getattr(episode.crop, a)) for a in "zyx"}:
        raise ValueError("Grille/région des prédictions incompatible avec le manifeste.")
    annotation = episode.annotation
    schema = LabelSchema.from_dict(annotation["labels"])
    mapping = {int(k): tuple(v) for k, v in annotation.get("object_labels", {}).items()}
    ids = meta["object_ids"]
    task = annotation.get("task", "prompted")
    if task not in ("prompted", "foreground"):
        raise ValueError("annotation.task doit être prompted ou foreground.")
    if task == "prompted" and any(i not in mapping for i in ids):
        raise ValueError("Associer chaque object_id à ses labels GT dans annotation.object_labels.")
    values = [v for i in ids if i in mapping for v in mapping[i]]
    if len(values) != len(set(values)) or any(v not in schema.foreground for v in values):
        raise ValueError("Correspondances GT non disjointes ou hors des labels foreground.")
    if any(not mapping[i] for i in ids if i in mapping):
        raise ValueError("Correspondance GT vide.")
    holdout = meta.get("holdout_z", [])
    subsets = ("all", "query", "support", "holdout") if holdout else ("all", "query", "support")
    names = ["union"] + [f"object_{i}" for i in ids if i in mapping]
    totals = {s: {name: Counts() for name in names} for s in subsets}
    empty_counts = {s: {name: 0 for name in names} for s in subsets}
    masks = np.load(predictions / "object_masks.npy", mmap_mode="r", allow_pickle=False)
    try:
        if masks.shape != (len(ids), *episode.crop.shape):
            raise ValueError("Forme des prédictions incompatible avec le crop.")
        with ExitStack() as stack:
            base = episode.manifest_path.parent
            gt = stack.enter_context(TiffVolume(volume_spec(annotation, base)))
            validity = annotation.get("validity")
            valid_reader = stack.enter_context(TiffVolume(volume_spec(validity, base))) if validity else None
            if gt.shape != episode.image.shape_zyx or (valid_reader and valid_reader.shape != gt.shape):
                raise ValueError("L'image, l'annotation et la validité doivent partager toute leur grille.")
            handle = stack.enter_context((output / "metrics_slices.csv").open("w", newline="", encoding="utf-8"))
            fields = ["z", "subset", "target", *(["holdout"] if holdout else []), *Counts().scores().keys()]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for local_z in range(episode.crop.shape[0]):
                z = local_z + episode.crop.z[0]
                raw = gt.plane(z, episode.crop)
                valid = _read_validity(valid_reader, z, episode)
                foreground, valid = schema.decode(raw, valid)
                truth = np.isin(raw, values) if task == "prompted" else foreground
                pred = masks[:, local_z].astype(bool)
                targets = {"union": (pred.any(axis=0), truth)}
                targets.update({f"object_{oid}": (pred[i], np.isin(raw, mapping[oid]))
                                for i, oid in enumerate(ids) if oid in mapping})
                subset = "support" if z in meta["support_z"] else "query"
                for name, (p, t) in targets.items():
                    counts = confusion(p, t, valid)
                    scopes = ["all", subset] + (["holdout"] if z in holdout else [])
                    for scope in scopes:
                        totals[scope][name] += counts
                        empty_counts[scope][name] += int(counts.scores()["both_empty"] is True)
                    writer.writerow({"z": z, "subset": subset, "target": name,
                                     **({"holdout": z in holdout} if holdout else {}), **counts.scores()})
        result = {"status": "evaluated", "task": task, "primary_subset": "holdout" if holdout else "query",
                  "unit": "voxel", "source_volume_id": episode.volume_id,
                  "subsets": {s: {n: {**v.scores(), "both_empty_slices": empty_counts[s][n]}
                                   for n, v in group.items()} for s, group in totals.items()}}
        write_json(output / "metrics_3d.json", result)
        return result
    finally:
        masks._mmap.close()


def _read_validity(reader, z: int, episode: Episode):
    if reader is None:
        return None
    arr = reader.plane(z, episode.crop)
    if not np.isin(arr, [0, 1]).all():
        raise ValueError("validity doit être un volume explicite 0/1.")
    return arr.astype(bool)
