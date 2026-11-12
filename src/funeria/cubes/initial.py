"""Support GT oracle sur un seul plan : lecture et validation des masques initiaux."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from ..contracts import Episode
from ..geometry import Crop
from ..io.manifest import volume_spec
from ..io.tiff import TiffVolume


def initial_spec(config: dict, episode: Episode, region: Crop):
    support = config.get("initial_masks")
    if support is None:
        return None
    allowed = {"path", "axes", "shape_zyx", "series", "z", "labels"}
    if not isinstance(support, dict) or set(support) - allowed:
        raise ValueError("initial_masks : path, axes, shape_zyx, series, z et labels uniquement.")
    spec = volume_spec(support, Path.cwd())
    if spec.shape_zyx != episode.image.shape_zyx:
        raise ValueError("Grilles image/masque initial incompatibles.")
    z, labels = support["z"], support["labels"]
    if type(z) is not int or not region.z[0] <= z < region.z[1]:
        raise ValueError("initial_masks.z doit etre un plan entier dans le crop.")
    if (not isinstance(labels, list) or not labels or len(set(labels)) != len(labels)
            or any(type(value) is not int or value <= 0 for value in labels)):
        raise ValueError("initial_masks.labels : labels positifs entiers distincts requis.")
    return spec, z, labels


def load_initial_masks(config: dict, episode: Episode, region: Crop) -> tuple[int | None, dict[int, np.ndarray]]:
    support = initial_spec(config, episode, region)
    if support is None:
        return None, {}
    spec, z, labels = support
    with TiffVolume(spec) as reader:
        raw = reader.plane(z, region)
    if raw.dtype.kind not in "bui":
        raise ValueError("Masque initial : labels entiers requis.")
    masks = {label: raw == label for label in labels}
    absent = [label for label, mask in masks.items() if not mask.any()]
    if absent:
        raise ValueError(f"Labels GT absents du crop sur Z={z} : {absent}.")
    return z, masks
