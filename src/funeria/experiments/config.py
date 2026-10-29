"""Configuration commune aux CLI YAML, Hydra et appels Python."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import math
import yaml
from ..propagation.config import DEFAULTS as PROTOCOL_DEFAULTS, normalize_protocol

DEFAULTS = {
    "source": {"manifest": None, "mask": None, "mask_axes": None, "mask_series": None},
    "region": {"mode": "centered", "center_z": None, "depth": 80, "z_bounds": None,
               "y": None, "x": None, "anchor_z": None},
    "objects": {"mode": "gt_points", "count": 12, "min_area": 50,
                "selection": "spatial", "ids": None, "seed": 0, "require_count": False,
                "label_policy": "positive"},
    "evaluation": {"mode": "inherit"},
    "protocol": PROTOCOL_DEFAULTS,
    "engine_config": "configs/sam2.yaml", "engine_overrides": {},
    "limits": {"max_frames": None, "max_output_gb": 20.0},
    "output": {"root": "runs/experiments", "name": None},
    "action": "run", "continue_on_error": False, "sweep": {}, "cases": [],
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
    cfg = merge(DEFAULTS, data, strict=True)
    for key in ("source", "region", "objects", "evaluation", "limits", "output", "engine_overrides", "sweep"):
        if not isinstance(cfg[key], dict):
            raise ValueError(f"{key} doit être un mapping.")
    for path, values in {
        "action": ("plan", "prepare", "run"),
        "region.mode": ("centered", "bounds", "full"),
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
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} doit être un chemin non vide.")
    if not isinstance(cfg["cases"], list):
        raise ValueError("cases doit être une liste.")
    cfg["protocol"] = normalize_protocol(cfg["protocol"])
    return cfg


def load_config(path: str | Path) -> dict:
    return normalize(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def absolute(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()
