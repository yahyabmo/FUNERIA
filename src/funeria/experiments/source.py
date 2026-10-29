"""Le manifeste source reste inchangé ; ses chemins sont résolus une seule fois."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from ..contracts import Episode, VolumeSpec
from ..geometry import Crop
from ..io.manifest import load_episode, volume_spec, resolve_path
from ..io.json_utils import read_document
from .config import absolute
from .regions import resolve_region


@dataclass
class Context:
    episode: Episode
    document: dict
    crop: Crop
    anchor: int
    mask: VolumeSpec | None
    annotation: dict | None


def rebase_spec(spec: dict, base: Path) -> dict:
    result = deepcopy(spec)
    result["path"] = str(resolve_path(base, result["path"]))
    if result.get("validity"):
        result["validity"] = rebase_spec(result["validity"], base)
    return result


def build_context(cfg: dict, cwd: Path) -> Context:
    path = absolute(cfg["source"]["manifest"], cwd)
    episode = load_episode(path)
    document = read_document(path)
    base = path.parent
    document["image"] = rebase_spec(document["image"], base)
    ann = rebase_spec(document["annotation"], base) if document.get("annotation") else None
    crop, anchor = resolve_region(cfg["region"], episode.image.shape_zyx, episode.anchor_z)
    cap = cfg["limits"]["max_frames"]
    if cap is not None and crop.shape[0] > cap:
        raise ValueError(f"{crop.shape[0]} coupes > limits.max_frames={cap}. Modifier la limite explicitement.")
    mask = None
    if cfg["source"]["mask"] is not None:
        spec = deepcopy(ann or document["image"])
        supplied = absolute(cfg["source"]["mask"], cwd)
        if ann and supplied != Path(ann["path"]):
            raise ValueError("source.mask diffère du masque d'annotation du manifeste.")
        spec["path"] = str(supplied)
        for field in ("axes", "series"):
            value = cfg["source"][f"mask_{field}"]
            if value is not None:
                if ann and value != ann.get(field, 0 if field == "series" else None):
                    raise ValueError(f"source.mask_{field} diffère de l'annotation.")
                spec[field] = value
        mask = volume_spec(spec, cwd)
    elif ann:
        mask = volume_spec(ann, cwd)
    if cfg["objects"]["mode"] != "existing" and mask is None:
        raise ValueError("Prompts GT : fournir source.mask ou une annotation dans le manifeste source.")
    if cfg["evaluation"]["mode"] in ("prompted", "foreground") and ann is None:
        raise ValueError("Évaluation demandée sans annotation. Déclarer son exhaustivité/validité d'abord.")
    document["annotation"] = ann
    return Context(episode, document, crop, anchor, mask, ann)
