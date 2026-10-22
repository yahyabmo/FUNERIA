"""Lecture partielle explicite. Aucun fallback silencieux vers imread(volume)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import tifffile
from ..contracts import VolumeSpec
from ..geometry import Crop


class TiffVolume:
    def __init__(self, spec: VolumeSpec):
        if len(spec.axes) != 3 or set(spec.axes) != set("ZYX"):
            raise ValueError("Déclarer une permutation de ZYX, pas un axe deviné.")
        self.spec = spec
        self._tif = tifffile.TiffFile(spec.path)
        self._mmap = None
        try:
            self._series = self._tif.series[spec.series]
            shape = self._series.shape
            if len(shape) != 3:
                raise ValueError(f"Seuls les TIFF scalaires 3D sont pris en charge : {shape}")
            self._perm = tuple(spec.axes.index(a) for a in "ZYX")
            self.shape = tuple(shape[i] for i in self._perm)
            if self.shape != tuple(spec.shape_zyx):
                raise ValueError(f"Dimensions réelles {self.shape} != manifeste {spec.shape_zyx}")
            self.dtype = self._series.dtype
            if self.dtype.kind not in "buif":
                raise ValueError(f"Type scalaire non pris en charge : {self.dtype}")
            try:
                self._mmap = tifffile.memmap(spec.path, series=spec.series, mode="r")
            except ValueError:
                self._validate_pages(shape)
        except BaseException:
            self.close()
            raise

    def _validate_pages(self, shape):
        pages = self._series.pages
        if self.spec.axes[0] != "Z" or len(pages) != shape[0]:
            raise ValueError("TIFF non mappable et non organisé en plans Z : convertir explicitement.")
        if any(tuple(p.shape) != tuple(shape[1:]) for p in pages):
            raise ValueError("Chaque page TIFF doit être un plan 2D complet.")

    def plane(self, z: int, crop: Crop | None = None) -> np.ndarray:
        if type(z) is not int or not 0 <= z < self.shape[0]:
            raise IndexError(z)
        if crop is not None:
            crop.validate_in(self.shape)
        if self._mmap is not None:
            # transpose est une vue ; seule la coupe demandée est copiée ensuite.
            plane = self._mmap.transpose(self._perm)[z]
        else:
            plane = self._series.pages[z].asarray()
            if self.spec.axes[1:] == "XY":
                plane = plane.T
        if crop is not None:
            plane = plane[slice(*crop.y), slice(*crop.x)]
        return np.array(plane, copy=True)

    def close(self):
        if self._mmap is not None:
            self._mmap._mmap.close()
            self._mmap = None
        if getattr(self, "_tif", None) is not None:
            self._tif.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
