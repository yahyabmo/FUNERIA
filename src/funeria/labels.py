"""Les labels sont des identifiants discrets, jamais des probabilités."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LabelSchema:
    foreground: tuple[int, ...]
    background: tuple[int, ...]
    ignore: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, data: dict):
        groups = [tuple(data.get(k, [])) for k in ("foreground", "background", "ignore")]
        values = sum(groups, ())
        if not groups[0] or not groups[1] or len(set(values)) != len(values):
            raise ValueError("Foreground/background non vides et groupes de labels disjoints requis.")
        if any(type(x) is not int for x in values):
            raise ValueError("Les identifiants de labels doivent être entiers.")
        return cls(*groups)

    def decode(self, raw: np.ndarray, valid: np.ndarray | None = None):
        if raw.dtype.kind not in "bui":
            raise ValueError("Une annotation discrète entière/booléenne est requise.")
        if valid is None:
            valid = np.ones(raw.shape, dtype=bool)
        if valid.shape != raw.shape or valid.dtype != bool:
            raise ValueError("Masque de validité incompatible.")
        allowed = self.foreground + self.background + self.ignore
        unknown = valid & ~np.isin(raw, allowed)
        if unknown.any():
            raise ValueError(f"Labels inconnus dans la zone valide : {np.unique(raw[unknown]).tolist()}")
        valid = valid & ~np.isin(raw, self.ignore)
        return np.isin(raw, self.foreground), valid
