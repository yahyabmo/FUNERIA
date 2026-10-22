"""Balayage cartésien et cas nommés : seule la configuration varie."""
from __future__ import annotations
from copy import deepcopy
from itertools import product
import yaml
from .config import normalize


def set_value(config: dict, path: str, value) -> None:
    parts = path.split(".")
    if not all(parts) or parts[0] in ("cases", "sweep", "hydra"):
        raise ValueError(f"Paramètre non modifiable ainsi : {path}")
    node = config
    open_map = parts[0] == "engine_overrides"
    for key in parts[:-1]:
        if key not in node:
            if not open_map:
                raise ValueError(f"Paramètre inconnu : {path}")
            node[key] = {}
        if not isinstance(node[key], dict):
            raise ValueError(f"Impossible de traverser {path}")
        node = node[key]
    if parts[-1] not in node and not open_map:
        raise ValueError(f"Paramètre inconnu : {path}")
    node[parts[-1]] = deepcopy(value)


def parse_assignment(text: str, *, sweep: bool = False):
    key, separator, raw = text.partition("=")
    if not separator or not key or not raw:
        raise ValueError(f"Attendu clé=valeur : {text!r}")
    value = yaml.safe_load(raw)
    if sweep:
        if not isinstance(value, list):
            value = yaml.safe_load(f"[{raw}]")
        if not value:
            raise ValueError(f"Balayage vide : {key}")
    return key, value


def expand(config: dict, assignments=(), sweeps=()) -> list[tuple[str, dict]]:
    base = deepcopy(config)
    for text in assignments:
        key, value = parse_assignment(text)
        set_value(base, key, value)
    dimensions = deepcopy(base.pop("sweep", {}))
    for text in sweeps:
        key, value = parse_assignment(text, sweep=True)
        dimensions[key] = value
    cases = base.pop("cases", [])
    if cases and dimensions:
        raise ValueError("Utiliser cases OU sweep, pas les deux dans la même campagne.")
    if cases:
        variants = []
        names = set()
        for case in cases:
            if not isinstance(case, dict) or set(case) != {"name", "overrides"}:
                raise ValueError("Chaque cas contient exactement name et overrides (clés pointées).")
            name = case["name"]
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("Nom de cas vide ou dupliqué.")
            names.add(name)
            cfg = deepcopy(base)
            if not isinstance(case["overrides"], dict):
                raise ValueError("overrides d'un cas doit être un mapping de clés pointées.")
            for key, value in case["overrides"].items():
                set_value(cfg, key, value)
            # Les réglages explicites de la CLI ont priorité sur les cas YAML.
            for text in assignments:
                key, value = parse_assignment(text)
                set_value(cfg, key, value)
            variants.append((name, normalize(cfg)))
        return variants
    for key, values in dimensions.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"sweep.{key} doit être une liste non vide.")
        set_value(deepcopy(base), key, values[0])
    variants = []
    for index, values in enumerate(product(*dimensions.values())):
        cfg = deepcopy(base)
        for key, value in zip(dimensions, values):
            set_value(cfg, key, value)
        variants.append((f"case_{index:03d}", normalize(cfg)))
    return variants
