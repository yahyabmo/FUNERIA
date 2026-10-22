"""Entrées/sorties de petites métadonnées, jamais des volumes."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import yaml


def read_document(path: str | Path) -> dict:
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle) if path.suffix == ".json" else yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Objet JSON/YAML attendu : {path}")
    return data


def _default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Type non sérialisable : {type(value)}")


def write_json(path: str | Path, data: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=_default)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text + "\n", encoding="utf-8")
    temp.replace(path)
