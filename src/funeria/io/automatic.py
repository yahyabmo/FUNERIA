"""Stockage d'une union automatique, sans inventer d'identités entre les coupes."""
from __future__ import annotations
from pathlib import Path
import shutil
import numpy as np
import tifffile
from .json_utils import write_json


class UnionStore:
    def __init__(self, path: Path, shape: tuple[int, int, int]):
        self.path, self.shape = Path(path), shape
        self.path.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(self.path).free < int(np.prod(shape)) * 2.2:
            raise OSError("Espace insuffisant pour l'union NumPy et TIFF.")
        self.data = np.lib.format.open_memmap(self.path / "union.npy", mode="w+",
                                             dtype=np.uint8, shape=shape)
        self.seen = np.zeros(shape[0], dtype=bool)

    def write(self, index: int, mask: np.ndarray) -> None:
        if type(index) is not int or not 0 <= index < self.shape[0] or self.seen[index]:
            raise ValueError("Indice de coupe invalide ou déjà écrit.")
        if mask.dtype != bool or mask.shape != self.shape[1:]:
            raise ValueError("Masque booléen natif requis.")
        self.data[index] = mask
        self.seen[index] = True

    def finish(self, metadata: dict) -> None:
        if not self.seen.all():
            raise RuntimeError("Prédictions incomplètes : toutes les coupes sont requises.")
        self.data.flush()
        tifffile.imwrite(self.path / "union.tif",
                         data=(self.data[z] for z in range(self.shape[0])),
                         shape=self.shape, dtype=np.uint8, bigtiff=True,
                         photometric="minisblack", metadata={"axes": "ZYX"})
        write_json(self.path / "metadata.json", {**metadata, "complete": True,
                   "mode": "automatic_independent_slices", "output": "binary_union",
                   "tracked_instances": False})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.data.flush()
        self.data._mmap.close()
