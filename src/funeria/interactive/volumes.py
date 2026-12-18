"""Volumes 640 / résolution d'origine et conversion des régions entre les deux grilles."""
from __future__ import annotations
from dataclasses import dataclass
import math
import os
from pathlib import Path
import numpy as np
import tifffile
from ..contracts import VolumeSpec
from ..geometry import Crop
from ..io.tiff import TiffVolume
from ..preprocessing import IntensityWindow, RGBFrames, fit_window

ROOT = Path(__file__).resolve().parents[3]
FULL_SHAPE = (1707, 1722, 1816)
# Grille 640 : padding vers un cube de 1816 puis zoom ordre 1 (FUNERIA/data/*_640.json).
PADS_ZYX = (54, 47, 0)
STEP = (1816 - 1) / (640 - 1)
REGIONS = {  # Coordonnées 640, identiques aux campagnes zeroshot640.
    "R1": Crop((224, 352), (160, 480), (160, 480)),
    "R2": Crop((64, 192), (192, 512), (64, 384)),
    "R3": Crop((448, 576), (160, 480), (160, 480)),
}
SOURCES = {
    "640": (ROOT.parent / "FUNERIA/data/SP141_US2187_image_640.tif",
            ROOT.parent / "FUNERIA/data/SP141_US2187_masks_640_uint16.tif", (640, 640, 640)),
    "full": (ROOT / "data/SP141_US2187_dataset_initial.tif",
             ROOT / "data/SP141_US2187_masks.tif", FULL_SHAPE),
}
# Autre urne (FUNERIA_URNE=SP402) : data/<urne>_image_*.tif et data/<urne>_masks_*_uint16.tif,
# déjà mis à l'échelle de la grille 640 de SP141 (même taille de voxel). Sans la variable : SP141.
URNE = os.environ.get("FUNERIA_URNE")
if URNE:
    _image = next((ROOT / "data").glob(f"{URNE}_image_*.tif"))
    _masks = next((ROOT / "data").glob(f"{URNE}_masks_*_uint16.tif"))
    SOURCES["640"] = (_image, _masks, tuple(tifffile.TiffFile(_image).series[0].shape))
WINDOW = {"mode": "percentile", "percentiles": [1, 99], "sample_slices": 16,
          "pixels_per_slice": 65536, "seed": 0}


def to_full(crop640: Crop) -> Crop:
    """Boîte d'origine couvrant les voxels 640 [a, b), bornée au volume d'origine."""
    bounds = []
    for (a, b), pad, size in zip((crop640.z, crop640.y, crop640.x), PADS_ZYX, FULL_SHAPE):
        start = max(0, math.floor(a * STEP) - pad)
        stop = min(size, math.ceil((b - 1) * STEP) - pad + 1)
        if stop <= start:
            raise ValueError("Région hors du volume d'origine (zone de padding).")
        bounds.append((start, stop))
    return Crop(*bounds)


def parse_crop(text: str) -> Crop:
    """'z0:z1,y0:y1,x0:x1' en coordonnées 640."""
    try:
        return Crop(*[tuple(int(v) for v in part.split(":")) for part in text.split(",")])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Crop attendu sous la forme z0:z1,y0:y1,x0:x1 : {text}") from exc


@dataclass
class Region:
    resolution: str
    crop: Crop
    crop640: Crop
    image: np.ndarray
    labels: np.ndarray | None
    window: IntensityWindow
    frames: RGBFrames
    reader: TiffVolume

    @property
    def offset(self) -> tuple[int, int, int]:
        return self.crop.z[0], self.crop.y[0], self.crop.x[0]

    def close(self):
        self.reader.close()


def load_region(resolution: str, crop640: Crop, with_labels: bool = True) -> Region:
    image_path, label_path, shape = SOURCES[resolution]
    crop = crop640 if resolution == "640" else to_full(crop640)
    crop.validate_in(shape)
    reader = TiffVolume(VolumeSpec(image_path, "ZYX", shape))
    try:
        window, _ = fit_window(reader, crop, WINDOW)
        sl = tuple(slice(*pair) for pair in (crop.z, crop.y, crop.x))
        image = np.asarray(tifffile.memmap(image_path, mode="r")[sl])
        labels = None
        if with_labels:
            labels = np.asarray(tifffile.memmap(label_path, mode="r")[sl]).astype(np.uint16)
        return Region(resolution, crop, crop640, image, labels, window,
                      RGBFrames(reader, crop, window), reader)
    except BaseException:
        reader.close()
        raise
