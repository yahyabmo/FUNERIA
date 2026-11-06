"""Native streaming instances with explicit late births and bounded disk storage."""
from contextlib import ExitStack
from pathlib import Path
import shutil
import numpy as np
from ..contracts import PredictionFrame
from .json_utils import write_json


class InstanceStreamStore:
    def __init__(self, path: Path, shape: tuple[int, int, int]):
        self.path, self.shape = Path(path), shape
        self.path.mkdir(parents=True, exist_ok=False)
        self.stack = ExitStack()
        self.ids: set[int] = set()
        self.seen = np.zeros(shape[0], bool)
        self.overlaps = 0
        if shutil.disk_usage(self.path).free < int(np.prod(shape)) * 12:
            raise OSError("Espace insuffisant pour les instances, la couverture et les TIFF.")
        try:
            for name, dtype in (("instances", np.uint32), ("union", np.uint8), ("coverage", np.uint8)):
                array = np.lib.format.open_memmap(
                    self.path / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
                setattr(self, name, array)
                self.stack.callback(self._close, array)
        except BaseException:
            self.stack.close()
            raise

    @staticmethod
    def _close(array):
        array.flush()
        array._mmap.close()

    def write(self, frame: PredictionFrame) -> None:
        z, ids, scores = frame.index, frame.object_ids, frame.logits
        if type(z) is not int or not 0 <= z < self.shape[0] or self.seen[z]:
            raise ValueError("Indice de sortie invalide ou duplique.")
        if (len(set(ids)) != len(ids) or any(type(oid) is not int or not 0 < oid <= 2**32-1 for oid in ids)
                or not self.ids <= set(ids) or scores.shape != (len(ids), *self.shape[1:])
                or scores.dtype.kind != "f" or not np.isfinite(scores).all()):
            raise ValueError("IDs persistants et logits flottants finis sur la grille native requis.")
        labels = np.zeros(self.shape[1:], np.uint32)
        if ids:
            order = np.argsort(ids)
            scores = scores[order]
            masks = scores > 0
            labels = np.asarray(ids, np.uint32)[order][scores.argmax(axis=0)]
            labels[~masks.any(axis=0)] = 0
            self.overlaps += int(np.count_nonzero(masks.sum(axis=0) > 1))
        self.instances[z], self.union[z], self.coverage[z] = labels, labels > 0, 1
        self.ids.update(ids)
        self.seen[z] = True

    def finish(self, metadata: dict) -> None:
        if not self.seen.all():
            raise RuntimeError("Exploration Z incomplete.")
        if set(metadata["birth_z"]) != {str(oid) for oid in self.ids}:
            raise ValueError("Naissances et identifiants de sortie incompatibles.")
        for array in (self.instances, self.union, self.coverage):
            array.flush()
        write_json(self.path / "metadata.json", {
            **metadata, "shape_zyx": self.shape, "object_ids": sorted(self.ids),
            "mode": "automatic_z_tracking", "complete": True, "tracked_instances": True,
            "identity_validated": False, "overlap_voxels": self.overlaps,
            "instance_conflict_policy": "largest_logit; ties: smallest_object_id"})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()
