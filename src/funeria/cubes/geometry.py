"""Pavage XYZ, réglages bornés et vues 2D d'un cube en coordonnées locales."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from typing import Iterator
import numpy as np
from ..geometry import Crop
from ..preprocessing import IntensityWindow


@dataclass(frozen=True)
class CubeOptions:
    size: tuple[int, int, int] = (64, 64, 64)
    overlap: tuple[int, int, int] = (16, 16, 16)
    axes: tuple[str, ...] = ("z", "y", "x")
    anchor_stride: int = 16
    max_candidates_per_cube: int = 16
    max_cubes: int = 64
    match_iou: float = 0.5
    min_overlap_voxels: int = 16
    duplicate_overlap: float = 0.8
    initialization: str = "all_anchors"
    discovery_period: int | None = None
    discovery_origin_z: int = 0

    def __post_init__(self):
        if len(self.size) != 3 or len(self.overlap) != 3:
            raise ValueError("size et overlap doivent contenir trois entiers ZYX.")
        for size, overlap in zip(self.size, self.overlap):
            if type(size) is not int or not 1 <= size <= 128:
                raise ValueError("Côté de cube entier entre 1 et 128 requis pour borner l'état SAM2.")
            if type(overlap) is not int or not 0 < overlap < size:
                raise ValueError("Chaque recouvrement doit vérifier 0 < overlap < size.")
        if not self.axes or len(set(self.axes)) != len(self.axes) or any(
                axis not in ("z", "y", "x") for axis in self.axes):
            raise ValueError("axes : sous-ensemble non vide et sans doublon de [z, y, x].")
        if self.initialization not in ("all_anchors", "first_z", "first_z_layer"):
            raise ValueError("initialization doit etre all_anchors, first_z ou first_z_layer.")
        if self.initialization != "all_anchors" and "z" not in self.axes:
            raise ValueError("L'initialisation sur la premiere couche exige l'axe z.")
        for name in ("anchor_stride", "max_candidates_per_cube", "max_cubes", "min_overlap_voxels"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} doit être un entier strictement positif.")
        if self.discovery_period is not None:
            if type(self.discovery_period) is not int or self.discovery_period < 1:
                raise ValueError("discovery_period doit etre un entier positif ou null.")
            if self.initialization != "all_anchors" or "z" not in self.axes:
                raise ValueError("La decouverte periodique Z exige all_anchors et l'axe z.")
        if type(self.discovery_origin_z) is not int or self.discovery_origin_z < 0:
            raise ValueError("discovery_origin_z doit etre un entier >= 0.")
        for name in ("match_iou", "duplicate_overlap"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} doit être fini dans ]0, 1].")
        for name in ("size", "overlap", "axes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


def _starts(bounds: tuple[int, int], size: int, overlap: int) -> list[int]:
    start, stop = bounds
    if stop - start <= size:
        return [start]
    values = list(range(start, stop - size + 1, size - overlap))
    if values[-1] != stop - size:
        values.append(stop - size)
    return values


def initialization_count(region: Crop, options: CubeOptions) -> int:
    if options.initialization != "first_z_layer":
        return int(options.initialization == "first_z")
    return len(_starts(region.y, options.size[1], options.overlap[1])) * len(
        _starts(region.x, options.size[2], options.overlap[2]))


def iter_cubes(region: Crop, options: CubeOptions) -> Iterator[Crop]:
    starts = [_starts(getattr(region, axis), size, overlap)
              for axis, size, overlap in zip("zyx", options.size, options.overlap)]
    # Initialiser tout XY avant toute decouverte profonde, puis revisiter aussi
    # le premier etage pour ne pas manquer les objets apparus apres sa coupe Z0.
    z_visits = ([starts[0][0]] if options.initialization == "first_z_layer" else []) + starts[0]
    for origin in product(z_visits, *starts[1:]):
        yield Crop(*((start, min(start + size, getattr(region, axis)[1]))
                     for axis, start, size in zip("zyx", origin, options.size)))


def anchor_indices(length: int, stride: int) -> list[int]:
    return sorted(set(range(0, length, stride)) | {length // 2, length - 1})


def oriented(array: np.ndarray, axis: str) -> np.ndarray:
    """Vue [coupe, ligne, colonne], sans copie ni rééchantillonnage."""
    return np.moveaxis(array, "zyx".index(axis), 0)


def best_seed(mask: np.ndarray, axes: tuple[str, ...]) -> tuple[str, int, np.ndarray]:
    if mask.ndim != 3 or mask.dtype != bool or not mask.any():
        raise ValueError("Un masque 3D booléen non vide est requis comme ancrage.")
    choices = []
    for axis in axes:
        planes = oriented(mask, axis)
        areas = planes.sum(axis=(1, 2))
        index = int(areas.argmax())
        choices.append((int(areas[index]), axis, index))
    _, axis, index = max(choices, key=lambda choice: choice[0])
    return axis, index, oriented(mask, axis)[index].copy()


class CubeFrames:
    """Les axes Y/X deviennent aussi des séquences d'images SAM2."""
    def __init__(self, raw: np.ndarray, axis: str, window: IntensityWindow):
        self.planes = oriented(raw, axis)
        self.shape = self.planes.shape
        self.window = window
        self._rgb: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: int) -> np.ndarray:
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        if index not in self._rgb:
            rgb = self.window.rgb(self.planes[index])
            rgb.setflags(write=False)
            self._rgb[index] = rgb
        return self._rgb[index]
