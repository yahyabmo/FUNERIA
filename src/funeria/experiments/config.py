"""Configuration commune aux CLI YAML, Hydra et appels Python."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import math
import yaml
from ..propagation.config import DEFAULTS as PROTOCOL_DEFAULTS, normalize_protocol

DEFAULTS = {
    "workflow": "guided",
    "source": {"manifest": None, "mask": None, "mask_axes": None, "mask_series": None},
    "region": {"mode": "centered", "center_z": None, "depth": 80, "z_bounds": None,
               "y": None, "x": None, "anchor_z": None},
    "objects": {"mode": "gt_points", "count": 12, "min_area": 50,
                "selection": "spatial", "ids": None, "seed": 0, "require_count": False,
                "label_policy": "positive", "negative_points": 0, "negative_margin": 8},
    "evaluation": {"mode": "inherit"},
    "protocol": PROTOCOL_DEFAULTS,
    "engine_config": "configs/sam2.yaml", "engine_overrides": {},
    "limits": {"max_frames": None, "max_output_gb": 20.0},
    "output": {"root": "runs/experiments", "name": None},
    "action": "run", "continue_on_error": False, "sweep": {}, "cases": [],
    "mask_supports": {"z": [], "min_area": 50, "max_objects": 16},
    "report": {"enabled": False, "interactive": False, "slices": 6},
}


def merge(base: dict, update: dict, *, strict: bool = False, prefix: str = "") -> dict:
    result = deepcopy(base)
    for key, value in update.items():
        path = f"{prefix}.{key}" if prefix else key
        if strict and key not in result:
            raise ValueError(f"Clé inconnue : {path}")
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            open_map = path in ("engine_overrides", "sweep") or path.startswith("engine_overrides.")
            result[key] = merge(result[key], value, strict=strict and not open_map, prefix=path)
        else:
            result[key] = deepcopy(value)
    return result


def positive_int(value, name: str, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} doit être un entier >= 1" + (" ou null." if allow_none else "."))


def normalize(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("La configuration doit être un mapping YAML.")
    data = {k: v for k, v in data.items() if k != "hydra"}
    if data.get("workflow", "guided") != "guided":
        data = merge({"region": {"mode": "inherit"}, "limits": {"max_output_gb": None}}, data)
    cfg = merge(DEFAULTS, data, strict=True)
    for key in ("source", "region", "objects", "evaluation", "limits", "output",
                "engine_overrides", "sweep", "mask_supports", "report"):
        if not isinstance(cfg[key], dict):
            raise ValueError(f"{key} doit être un mapping.")
    for path, values in {
        "action": ("plan", "prepare", "run"),
        "workflow": ("guided", "prediction", "guided_masks", "cubes", "rapid", "automatic"),
        "region.mode": ("centered", "bounds", "full", "inherit"),
        "objects.mode": ("gt_points", "gt_boxes", "existing"),
        "objects.selection": ("spatial", "largest", "random", "ids"),
        "objects.label_policy": ("positive", "declared"),
        "evaluation.mode": ("inherit", "none", "prompted", "foreground"),
    }.items():
        node = cfg
        for key in path.split("."):
            node = node[key]
        if node not in values:
            raise ValueError(f"{path} doit appartenir à {values}.")
    positive_int(cfg["objects"]["count"], "objects.count", allow_none=True)
    positive_int(cfg["objects"]["min_area"], "objects.min_area")
    negative = cfg["objects"]["negative_points"]
    if type(negative) is not int or negative < 0:
        raise ValueError("objects.negative_points doit être un entier >= 0.")
    positive_int(cfg["objects"]["negative_margin"], "objects.negative_margin")
    if negative and cfg["objects"]["mode"] == "existing":
        raise ValueError("objects.negative_points ne modifie pas les prompts existing.")
    positive_int(cfg["limits"]["max_frames"], "limits.max_frames", allow_none=True)
    if type(cfg["objects"]["seed"]) is not int or not 0 <= cfg["objects"]["seed"] < 2**32:
        raise ValueError("objects.seed doit être un entier dans [0, 2**32[.")
    for name, value in (("continue_on_error", cfg["continue_on_error"]),
                        ("objects.require_count", cfg["objects"]["require_count"])):
        if type(value) is not bool:
            raise ValueError(f"{name} doit être booléen.")
    budget = cfg["limits"]["max_output_gb"]
    if budget is not None and (type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0):
        raise ValueError("limits.max_output_gb doit être positif ou null.")
    for name, value in (("source.manifest", cfg["source"]["manifest"]), ("engine_config", cfg["engine_config"]),
                        ("output.root", cfg["output"]["root"])):
        if name == "source.manifest" and value is None and cfg["workflow"] != "guided":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} doit être un chemin non vide.")
    if not isinstance(cfg["cases"], list):
        raise ValueError("cases doit être une liste.")
    cfg["protocol"] = normalize_protocol(cfg["protocol"])
    if cfg["workflow"] == "guided" and cfg["region"]["mode"] == "inherit":
        raise ValueError("region.mode=inherit concerne les moteurs natifs ; utiliser bounds pour guided.")
    if cfg["region"]["mode"] == "inherit" and (cfg["region"]["center_z"] is not None
                                               or cfg["region"]["depth"] != DEFAULTS["region"]["depth"]):
        raise ValueError("center_z et depth exigent region.mode=centered ; sinon utiliser region.z_bounds.")
    if cfg["workflow"] in ("automatic", "rapid", "cubes", "guided_masks") and cfg["region"]["anchor_z"] is not None:
        raise ValueError("Ce moteur definit ses ancrages dans cubes, schedule ou mask_supports, pas region.anchor_z.")
    if cfg["workflow"] != "guided":
        for key in ("objects", "evaluation", "protocol"):
            if cfg[key] != DEFAULTS[key]:
                raise ValueError(f"{key} concerne workflow=guided ; utiliser engine_overrides pour ce moteur.")
        if any(cfg["source"][key] is not None for key in ("mask", "mask_axes", "mask_series")):
            raise ValueError("Ce workflow utilise l'annotation du manifeste, pas source.mask.")
    supports = cfg["mask_supports"]
    if cfg["workflow"] != "guided_masks" and supports != DEFAULTS["mask_supports"]:
        raise ValueError("mask_supports exige workflow=guided_masks.")
    positive_int(supports["min_area"], "mask_supports.min_area")
    positive_int(supports["max_objects"], "mask_supports.max_objects")
    zs = supports["z"]
    if (not isinstance(zs, list) or any(type(z) is not int or z < 0 for z in zs)
            or zs != sorted(set(zs)) or (cfg["workflow"] == "guided_masks" and not zs)):
        raise ValueError("mask_supports.z : plans entiers tries et distincts, non vides pour guided_masks.")
    report = cfg["report"]
    if any(type(report[key]) is not bool for key in ("enabled", "interactive")):
        raise ValueError("report.enabled et report.interactive doivent etre booleens.")
    if type(report["slices"]) is not int or not 1 <= report["slices"] <= 12:
        raise ValueError("report.slices doit etre un entier entre 1 et 12.")
    if cfg["workflow"] == "automatic" and report["interactive"]:
        raise ValueError("automatic produit une union sans IDs : utiliser report.interactive=false.")
    return cfg


def load_config(path: str | Path) -> dict:
    return normalize(_inherited(Path(path).resolve(), ()))


def _inherited(path: Path, parents: tuple[Path, ...]) -> dict:
    if path in parents:
        raise ValueError(f"Heritage de configuration cyclique : {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"La configuration doit etre un mapping YAML : {path}")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError("extends doit designer un fichier YAML.")
    return merge(_inherited(absolute(parent, path.parent), (*parents, path)), data)


def absolute(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()
