"""Un choix de région produit un Crop et un ancrage, sans lire les pixels."""
from __future__ import annotations
from ..geometry import Crop
from .config import positive_int


def resolve_region(options: dict, shape: tuple, default_anchor: int) -> tuple[Crop, int]:
    mode = options["mode"]
    if mode == "centered":
        positive_int(options["depth"], "region.depth")
        center = options["center_z"] if options["center_z"] is not None else default_anchor
        if type(center) is not int:
            raise ValueError("region.center_z doit être un entier.")
        start = center - options["depth"] // 2
        z = (start, start + options["depth"])
        anchor = center
    elif mode == "bounds":
        if not isinstance(options["z_bounds"], (list, tuple)) or len(options["z_bounds"]) != 2:
            raise ValueError("region.mode=bounds exige region.z_bounds=[début,fin].")
        z = tuple(options["z_bounds"])
        if any(type(v) is not int for v in z):
            raise ValueError("region.z_bounds doit contenir deux entiers.")
        anchor = (z[0] + z[1]) // 2
    else:
        z, anchor = (0, shape[0]), shape[0] // 2
    xy = []
    for axis, extent in (("y", shape[1]), ("x", shape[2])):
        value = options[axis]
        if value is not None and not isinstance(value, (list, tuple)):
            raise ValueError(f"region.{axis} doit être null ou [début,fin].")
        xy.append(tuple(value) if value is not None else (0, extent))
    try:
        crop = Crop(z, *xy)
        crop.validate_in(shape)
    except ValueError as exc:
        raise ValueError(f"Région hors volume {shape} ou invalide. Aucune borne n'est tronquée : {exc}") from exc
    if options["anchor_z"] is not None:
        anchor = options["anchor_z"]
    if type(anchor) is not int:
        raise ValueError("region.anchor_z doit être entier ou null.")
    crop.local_z(anchor)
    return crop, anchor
