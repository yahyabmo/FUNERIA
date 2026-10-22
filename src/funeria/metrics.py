"""Comptes entiers additifs. Dice volumique != moyenne des Dice par coupe."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(*(getattr(self, k) + getattr(other, k) for k in ("tp", "fp", "fn", "tn")))

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def scores(self) -> dict:
        out = {**asdict(self), "evaluated_voxels": self.n}
        if self.n == 0:
            return {**out, **dict.fromkeys(("dice", "iou", "precision", "recall")), "both_empty": None}
        den = 2*self.tp + self.fp + self.fn
        return {**out, "dice": 2*self.tp/den if den else 1.0,
                "iou": self.tp/(self.tp+self.fp+self.fn) if den else 1.0,
                "precision": self.tp/(self.tp+self.fp) if self.tp+self.fp else None,
                "recall": self.tp/(self.tp+self.fn) if self.tp+self.fn else None,
                "both_empty": den == 0}


def confusion(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> Counts:
    if pred.dtype != bool or target.dtype != bool or pred.shape != target.shape:
        raise ValueError("Prédiction/cible : tableaux booléens de même forme attendus.")
    if valid is None:
        valid = np.ones_like(target)
    if valid.shape != target.shape or valid.dtype != bool:
        raise ValueError("Masque de validité booléen, de même forme, requis.")
    p, t = pred[valid], target[valid]
    return Counts(int(np.count_nonzero(p & t)), int(np.count_nonzero(p & ~t)),
                  int(np.count_nonzero(~p & t)), int(np.count_nonzero(~p & ~t)))
