"""Fenêtrage fixe par épisode, sans aucune lecture des annotations."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .geometry import Crop
from .io.tiff import TiffVolume


@dataclass(frozen=True)
class IntensityWindow:
    lower: float
    upper: float

    def __post_init__(self):
        if not np.isfinite([self.lower, self.upper]).all() or self.upper <= self.lower:
            raise ValueError("Fenêtrage dégénéré : choisir lower < upper, tous deux finis.")

    def rgb(self, plane: np.ndarray) -> np.ndarray:
        if not np.isfinite(plane).all():
            raise ValueError("Intensités NaN/Inf : décider d'un traitement explicite.")
        image = (plane.astype(np.float32) - self.lower) / (self.upper - self.lower)
        grey = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
        return np.repeat(grey[..., None], 3, axis=-1)


def fit_window(reader: TiffVolume, crop: Crop, cfg: dict) -> tuple[IntensityWindow, dict]:
    mode = cfg.get("mode", "fixed")
    if mode == "fixed":
        window = IntensityWindow(float(cfg["lower"]), float(cfg["upper"]))
        return window, {"mode": mode, "lower": window.lower, "upper": window.upper}
    if mode != "percentile":
        raise ValueError(f"Prétraitement inconnu : {mode}")
    lo, hi = cfg.get("percentiles", [1, 99])
    n, cap = cfg.get("sample_slices", 16), cfg.get("pixels_per_slice", 65536)
    if not 0 <= lo < hi <= 100 or n < 1 or cap < 1:
        raise ValueError("Paramètres d'échantillonnage invalides.")
    indices = np.unique(np.linspace(*[crop.z[0], crop.z[1]-1], min(n, crop.shape[0])).astype(int))
    rng = np.random.default_rng(cfg.get("seed", 0))
    samples = []
    for z in indices:
        arr = reader.plane(int(z), crop).ravel()
        if not np.isfinite(arr).all():
            raise ValueError("NaN/Inf dans l'échantillon d'intensité.")
        if len(arr) > cap:
            arr = arr[rng.choice(len(arr), cap, replace=False)]
        samples.append(arr.astype(np.float32))
    lower, upper = np.percentile(np.concatenate(samples), [lo, hi])
    window = IntensityWindow(float(lower), float(upper))
    return window, {"mode": mode, "scope": "input_episode_no_labels", "lower": window.lower,
                    "upper": window.upper, "sampled_z": indices.tolist(), "settings": cfg}


class RGBFrames:
    """Accès paresseux : une coupe native -> un plan RGB8. Aucun cache global."""
    def __init__(self, reader: TiffVolume, crop: Crop, window: IntensityWindow):
        self.reader, self.crop, self.window = reader, crop, window
        self.shape = crop.shape

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.window.rgb(self.reader.plane(index + self.crop.z[0], self.crop))
