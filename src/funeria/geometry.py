"""Conventions : tableaux ZYX, points XY, bornes de crop [début, fin[."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Crop:
    z: tuple[int, int]
    y: tuple[int, int]
    x: tuple[int, int]

    def __post_init__(self):
        for pair in (self.z, self.y, self.x):
            if len(pair) != 2 or any(type(v) is not int for v in pair):
                raise ValueError("Les bornes de crop doivent être deux entiers.")
            if not 0 <= pair[0] < pair[1]:
                raise ValueError(f"Crop invalide : {pair}")

    @classmethod
    def from_dict(cls, data: dict) -> Crop:
        return cls(**{axis: tuple(data[axis]) for axis in "zyx"})

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(b - a for a, b in (self.z, self.y, self.x))

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return tuple(slice(a, b) for a, b in (self.z, self.y, self.x))

    def validate_in(self, shape: tuple[int, ...]) -> None:
        if len(shape) != 3 or any(b > n for (_, b), n in zip((self.z, self.y, self.x), shape)):
            raise ValueError(f"Crop {self} hors volume {shape}")

    def local_z(self, global_z: int) -> int:
        if not self.z[0] <= global_z < self.z[1]:
            raise ValueError(f"Coupe {global_z} hors de {self.z}")
        return global_z - self.z[0]

    def local_points(self, points) -> np.ndarray:
        arr = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if not np.isfinite(arr).all():
            raise ValueError("Coordonnées non finies.")
        arr = arr - np.array([self.x[0], self.y[0]], dtype=np.float32)
        if len(arr) and (np.any(arr < 0) or np.any(arr[:, 0] > self.shape[2] - 1)
                         or np.any(arr[:, 1] > self.shape[1] - 1)):
            raise ValueError("Point hors crop (coordonnées XY de centres de pixels).")
        return arr

    def local_box(self, box) -> np.ndarray:
        # Contrairement aux crops, les coins d'une boîte désignent des centres de pixels.
        pts = self.local_points(np.asarray(box).reshape(2, 2))
        if np.any(pts[1] <= pts[0]):
            raise ValueError("Boîte XYXY dégénérée ou inversée.")
        return pts.reshape(4)

    def metadata(self) -> dict:
        return {"axes": "ZYX", "crop_bounds": {a: getattr(self, a) for a in "zyx"},
                "shape_zyx": self.shape, "offset_zyx": [self.z[0], self.y[0], self.x[0]],
                "resampling": "none", "coordinate_reference": "input_tiff_grid"}
