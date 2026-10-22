"""Un manifeste correspond à un épisode. Les chemins sont relatifs à ce fichier."""
from __future__ import annotations
from pathlib import Path
from ..contracts import Episode, VolumeSpec
from ..geometry import Crop
from .json_utils import read_document


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def volume_spec(data: dict, base: Path) -> VolumeSpec:
    shape = tuple(data["shape_zyx"])
    if len(shape) != 3 or any(type(v) is not int or v < 1 for v in shape):
        raise ValueError("shape_zyx doit contenir trois entiers strictement positifs.")
    series = data.get("series", 0)
    if type(series) is not int or series < 0:
        raise ValueError("Indice de série TIFF invalide.")
    return VolumeSpec(resolve_path(base, data["path"]), data["axes"], shape, series)


def load_episode(path: str | Path) -> Episode:
    path = Path(path).resolve()
    data = read_document(path)
    if data.get("schema_version") != 1:
        raise ValueError("schema_version: 1 requis.")
    for key in ("episode_id", "specimen_id", "volume_id", "split"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Champ requis : {key}")
    image = volume_spec(data["image"], path.parent)
    crop = Crop.from_dict(data["crop"])
    crop.validate_in(image.shape_zyx)
    anchor = data["anchor_z"]
    if type(anchor) is not int:
        raise ValueError("anchor_z doit être entier.")
    crop.local_z(anchor)
    spacing = data.get("spacing_zyx")
    unit = data.get("unit")
    if (spacing is None) != (unit is None):
        raise ValueError("Fournir ensemble spacing_zyx et unit, ou les laisser null.")
    if spacing is not None:
        import math
        if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
            raise ValueError("Espacement invalide.")
        spacing = tuple(spacing)
    annotation = data.get("annotation")
    if annotation is not None:
        volume_spec(annotation, path.parent)
        if type(annotation.get("exhaustive")) is not bool:
            raise ValueError("Déclarer explicitement annotation.exhaustive.")
        if not annotation["exhaustive"] and not annotation.get("validity"):
            raise ValueError("Annotation partielle : fournir un volume validity 0/1.")
    return Episode(data["episode_id"], data["specimen_id"], data["volume_id"], data["split"],
                   image, crop, anchor, resolve_path(path.parent, data["prompts"]), path,
                   annotation, spacing, unit)
