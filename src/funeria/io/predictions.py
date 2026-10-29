"""Écriture incrémentale sur disque ; garde les masques par objet avant arbitrage."""
from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
from ..contracts import PredictionFrame
from .json_utils import write_json


class PredictionStore:
    def __init__(self, path: Path, shape: tuple[int, int, int], object_ids: tuple[int, ...],
                 threshold: float = 0.0, save_logits: bool = False, *, extra_bytes: int = 0):
        self.path, self.shape = Path(path), shape
        self.ids = tuple(sorted(object_ids))
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Identifiants de sortie vides ou dupliqués.")
        if not np.isfinite(threshold):
            raise ValueError("Seuil non fini.")
        if type(extra_bytes) is not int or extra_bytes < 0:
            raise ValueError("Réserve disque supplémentaire invalide.")
        self.threshold, self.seen = threshold, np.zeros(shape[0], dtype=bool)
        self.path.mkdir(parents=True, exist_ok=False)
        estimated = int(np.prod(shape)) * (len(self.ids) * (5 if save_logits else 1) + 5) + extra_bytes
        if shutil.disk_usage(self.path).free < estimated * 1.1:
            raise OSError(f"Espace disque insuffisant : au moins {estimated} octets nécessaires.")
        self.masks = self._new("object_masks", np.uint8, (len(self.ids), *shape))
        self.union = self._new("union", np.uint8, shape)
        self.instances = self._new("instances", np.uint32, shape)
        self.logits = self._new("logits", np.float32, (len(self.ids), *shape)) if save_logits else None
        self.overlaps = 0

    def _new(self, name, dtype, shape):
        return np.lib.format.open_memmap(self.path / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    def write(self, frame: PredictionFrame):
        z = frame.index
        if type(z) is not int or not 0 <= z < self.shape[0] or self.seen[z]:
            raise ValueError(f"Index de sortie manquant/invalide/dupliqué : {z}")
        if len(set(frame.object_ids)) != len(self.ids) or set(frame.object_ids) != set(self.ids):
            raise ValueError("Le backend doit retourner chaque objet une fois par coupe.")
        if frame.logits.shape != (len(self.ids), *self.shape[1:]):
            raise ValueError(f"Sortie non native : {frame.logits.shape}")
        if frame.logits.dtype.kind != 'f' or not np.isfinite(frame.logits).all():
            raise ValueError("Logits flottants finis requis ; ne pas passer des probabilités.")
        order = [frame.object_ids.index(oid) for oid in self.ids]
        scores = frame.logits[order]
        masks = scores > self.threshold
        union = masks.any(axis=0)
        winner = np.argmax(scores, axis=0)
        labels = np.asarray(self.ids, dtype=np.uint32)[winner]
        labels[~union] = 0
        self.masks[:, z] = masks
        self.union[z], self.instances[z] = union, labels
        if self.logits is not None:
            self.logits[:, z] = scores
        self.overlaps += int(np.count_nonzero(masks.sum(axis=0) > 1))
        self.seen[z] = True

    def finish(self, metadata: dict):
        if not self.seen.all():
            raise RuntimeError(f"Prédictions absentes aux indices {np.flatnonzero(~self.seen).tolist()}")
        self.flush()
        write_json(self.path / "metadata.json", {**metadata, "object_ids": self.ids,
                   "shape_zyx": self.shape, "logit_threshold": self.threshold,
                   "overlap_voxels": self.overlaps, "instance_conflict_policy":
                   "largest_logit; ties: smallest_object_id", "complete": True})

    def flush(self):
        for arr in (self.masks, self.union, self.instances, self.logits):
            if arr is not None:
                arr.flush()

    def close(self):
        for name in ("masks", "union", "instances", "logits"):
            arr = getattr(self, name, None)
            if arr is not None:
                arr.flush()
                arr._mmap.close()
                setattr(self, name, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
