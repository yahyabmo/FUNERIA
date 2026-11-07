"""Registre global sur disque : identités géométriques, jamais une ressemblance supposée."""
from __future__ import annotations
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import numpy as np
from ..geometry import Crop
from ..io.json_utils import write_json
from .geometry import CubeOptions


class ObjectMemory:
    def __init__(self, path: Path, region: Crop, options: CubeOptions):
        self.path, self.region, self.options = Path(path), region, options
        self.path.mkdir(parents=True, exist_ok=False)
        # Instances + couverture + union, puis exports TIFF instances/union.
        if shutil.disk_usage(self.path).free < int(np.prod(region.shape)) * 12:
            raise OSError("Espace disque insuffisant pour le registre et ses exports.")
        self.objects: dict[int, dict] = {}
        self.decisions: dict[str, int] = {}
        self.completed_cubes: list[dict] = []
        self._resources = ExitStack()
        try:
            self.instances = np.lib.format.open_memmap(
                self.path / "instances.npy", mode="w+", dtype=np.uint32, shape=region.shape)
            self._resources.callback(self._close_array, self.instances)
            self.coverage = np.lib.format.open_memmap(
                self.path / "coverage.npy", mode="w+", dtype=np.uint8, shape=region.shape)
            self._resources.callback(self._close_array, self.coverage)
            self.events = self._resources.enter_context(
                (self.path / "observations.jsonl").open("w", encoding="utf-8"))
        except BaseException:
            self.close()
            raise

    def _slices(self, cube: Crop) -> tuple[slice, slice, slice]:
        pairs = [(getattr(cube, a), getattr(self.region, a)) for a in "zyx"]
        if any(start < low or stop > high for (start, stop), (low, high) in pairs):
            raise ValueError("Cube hors de la région explorée.")
        return tuple(slice(start - low, stop - low)
                     for (start, stop), (low, _) in pairs)

    def labels(self, cube: Crop) -> np.ndarray:
        return np.array(self.instances[self._slices(cube)], copy=True)

    def plane_labels(self, cube: Crop, axis: str, anchor: int) -> np.ndarray:
        if axis not in ("z", "y", "x") or type(anchor) is not int:
            raise ValueError("Axe ZYX et ancrage entier requis.")
        planes = np.moveaxis(self.instances[self._slices(cube)], "zyx".index(axis), 0)
        if not 0 <= anchor < len(planes):
            raise ValueError("Ancrage hors du cube.")
        return np.array(planes[anchor], copy=True)

    def record(self, decision: str, cube_index: int, **details) -> None:
        self.decisions[decision] = self.decisions.get(decision, 0) + 1
        self.events.write(json.dumps(
            {"cube": cube_index, "decision": decision, **details}, allow_nan=False) + "\n")
        self.events.flush()

    def observe(self, mask: np.ndarray, cube: Crop, cube_index: int,
                source: dict, preferred_id: int | None = None) -> int | None:
        if mask.shape != cube.shape or mask.dtype != bool:
            raise ValueError("Masque booléen aux dimensions natives du cube requis.")
        if preferred_id is not None and preferred_id not in self.objects:
            raise ValueError("Identifiant d'ancrage absent du registre.")
        slices = self._slices(cube)
        labels = self.labels(cube)
        if not mask.any():
            self.record("empty_prediction", cube_index, source=source)
            return None
        ids, counts = np.unique(labels[mask & (labels > 0)], return_counts=True)
        intersections = {int(oid): int(count) for oid, count in zip(ids, counts)}
        seen = (self.coverage[slices] > 0) | (labels > 0)
        candidate_seen = int(np.count_nonzero(mask & seen))
        scores = {oid: count / (candidate_seen + int(np.count_nonzero(labels == oid)) - count)
                  for oid, count in intersections.items()}
        evidence = {"source": source, "intersections": intersections,
                    "overlap_iou": scores, "preferred_id": preferred_id}
        if len(intersections) > 1:
            self.record("ambiguous_multiple_objects", cube_index, **evidence)
            return None
        if intersections:
            oid = next(iter(intersections))
            if (intersections[oid] < self.options.min_overlap_voxels
                    or scores[oid] < self.options.match_iou
                    or preferred_id not in (None, oid)):
                self.record("insufficient_overlap", cube_index, **evidence)
                return None
            decision = "matched"
        elif preferred_id is not None:
            self.record("lost_seed", cube_index, **evidence)
            return None
        else:
            oid = len(self.objects) + 1
            if oid > np.iinfo(np.uint32).max:
                raise OverflowError("Trop d'objets pour les labels uint32.")
            decision = "new"
        added = int(np.count_nonzero(mask & (labels == 0)))
        destination = self.instances[slices]
        destination[mask] = oid
        bounds = []
        for axis in range(3):
            positions = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
            offset = getattr(cube, "zyx"[axis])[0]
            bounds.append([int(positions[0]) + offset, int(positions[-1]) + offset + 1])
        if oid not in self.objects:
            self.objects[oid] = {"object_id": oid, "bbox_zyx": bounds, "voxels": 0,
                                 "cubes": [], "observations": 0}
        entry = self.objects[oid]
        entry["bbox_zyx"] = [[min(a[0], b[0]), max(a[1], b[1])]
                             for a, b in zip(entry["bbox_zyx"], bounds)]
        entry["voxels"] += added
        entry["observations"] += 1
        if cube_index not in entry["cubes"]:
            entry["cubes"].append(cube_index)
        self.record(decision, cube_index, object_id=oid, added_voxels=added, **evidence)
        return oid

    def finish_cube(self, cube: Crop, cube_index: int) -> None:
        self.coverage[self._slices(cube)] = 1
        self.instances.flush()
        self.coverage.flush()
        self.completed_cubes.append({"index": cube_index, "crop": cube.metadata()["crop_bounds"]})
        self._save_registry()

    def _save_registry(self) -> None:
        write_json(self.path / "objects.json",
                   {"objects": list(self.objects.values()), "decisions": self.decisions,
                    "completed_cubes": self.completed_cubes,
                    "identity_policy": "geometric_overlap_only_no_remote_reidentification"})

    def finish(self, metadata: dict) -> None:
        for plane in self.coverage:
            if not plane.all():
                raise RuntimeError("Exploration incomplète : des voxels ne sont pas couverts.")
        union = np.lib.format.open_memmap(
            self.path / "union.npy", mode="w+", dtype=np.uint8, shape=self.region.shape)
        try:
            for z in range(self.region.shape[0]):
                union[z] = self.instances[z] > 0
            union.flush()
        finally:
            union._mmap.close()
        self._save_registry()
        write_json(self.path / "metadata.json",
                   {**metadata, **self.region.metadata(), "complete": True,
                    "mode": "experimental_cube_memory", "tracked_instances": True,
                    "object_ids": sorted(self.objects), "decisions": self.decisions,
                    "instance_conflict_policy": "reject_ambiguous_preserve_existing_labels",
                    "identity_validated": False})

    def close(self) -> None:
        self._resources.close()

    @staticmethod
    def _close_array(array: np.memmap) -> None:
        array.flush()
        array._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
