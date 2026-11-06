"""Découvrir, propager, voter entre axes, puis associer chaque candidat au registre."""
from __future__ import annotations
from contextlib import closing
import numpy as np
from ..contracts import Prompt
from ..geometry import Crop
from ..io.tiff import TiffVolume
from ..preprocessing import IntensityWindow
from .geometry import CubeFrames, CubeOptions, anchor_indices, best_seed, initialization_count, oriented
from .memory import ObjectMemory
from .proposals import merge_proposal
from .sam2 import CubeBackend


class CubeExplorer:
    def __init__(self, memory: ObjectMemory, backend: CubeBackend,
                 window: IntensityWindow, options: CubeOptions, foreground_threshold: float):
        if not np.isfinite(foreground_threshold):
            raise ValueError("Seuil de premier plan fini requis.")
        self.memory, self.backend = memory, backend
        self.window, self.options = window, options
        self.threshold = foreground_threshold
        self.attempts = 0
        self._frames: dict[str, CubeFrames] = {}

    def _track(self, raw: np.ndarray, axis: str, anchor: int, mask: np.ndarray) -> np.ndarray:
        frames = self._frames[axis] if self._frames else CubeFrames(raw, axis, self.window)
        result = np.zeros(raw.shape, dtype=bool)
        planes = oriented(result, axis)
        seen = np.zeros(len(frames), dtype=bool)
        prompt = Prompt(1, anchor, "automatic_cube_mask", mask=mask.copy())
        for reverse in ([False, True] if anchor > 0 else [False]):
            with closing(self.backend.propagate(frames, [prompt], anchor, reverse)) as stream:
                for frame in stream:
                    index = frame.index
                    if type(index) is not int or not 0 <= index < len(frames):
                        raise ValueError("SAM2 a retourné un indice hors du cube.")
                    if reverse and index == anchor:
                        continue
                    if (seen[index] or frame.object_ids != (1,)
                            or frame.logits.shape != (1, *frames.shape[1:])
                            or frame.logits.dtype.kind != "f"
                            or not np.isfinite(frame.logits).all()):
                        raise ValueError("SAM2 doit retourner une fois chaque coupe avec un objet et des logits finis.")
                    prediction = mask if index == anchor else frame.logits[0] > 0
                    planes[index] = prediction & (frames.planes[index] > self.threshold)
                    seen[index] = True
        if not seen.all():
            raise RuntimeError("Propagation SAM2 incomplète dans le cube.")
        return result

    def _candidate(self, raw: np.ndarray, axis: str, anchor: int, mask: np.ndarray) -> np.ndarray:
        self.attempts += 1
        if self.attempts > self.options.max_candidates_per_cube:
            raise RuntimeError("Limite max_candidates_per_cube atteinte : réduire le crop "
                               "ou augmenter explicitement cette limite après contrôle mémoire.")
        initial = self._track(raw, axis, anchor, mask)
        if not initial.any():
            return initial
        votes = initial.astype(np.uint8)
        for other_axis in self.options.axes:
            if other_axis != axis:
                _, index, seed = best_seed(initial, (other_axis,))
                votes += self._track(raw, other_axis, index, seed)
        return votes >= len(self.options.axes) // 2 + 1

    def _known_seed(self, mask: np.ndarray, labels: np.ndarray) -> int | None:
        ids, counts = np.unique(labels[mask], return_counts=True)
        foreground = [(int(oid), int(count)) for oid, count in zip(ids, counts) if oid]
        if len(foreground) == 1:
            oid, count = foreground[0]
            # Même quelques pixels inconnus peuvent prolonger un objet au bord d'un cube.
            if count == int(mask.sum()):
                return oid
        return None

    def _discover(self, rgb: np.ndarray, plane: np.ndarray,
                  labels: np.ndarray) -> list[tuple[np.ndarray, float]]:
        proposals: list[tuple[np.ndarray, float]] = []
        with closing(self.backend.proposals(rgb, plane)) as stream:
            for mask, score in stream:
                if (mask.shape != plane.shape or mask.dtype != bool or not mask.any()
                        or not np.isfinite(score)):
                    raise ValueError("Découverte : masque booléen non vide natif et score fini requis.")
                if self._known_seed(mask, labels) is not None:
                    continue
                merge_proposal(proposals, mask, score, self.options.duplicate_overlap)
                if len(proposals) + self.attempts > self.options.max_candidates_per_cube:
                    raise RuntimeError("Trop de propositions distinctes pour max_candidates_per_cube. "
                                       "Réduire le crop ou ajuster les filtres de découverte.")
        return sorted(proposals, key=lambda proposal: proposal[1], reverse=True)

    def process(self, reader: TiffVolume, cube: Crop, cube_index: int) -> None:
        raw = np.empty(cube.shape, dtype=reader.dtype)
        for index, z in enumerate(range(*cube.z)):
            raw[index] = reader.plane(z, cube)
        if not np.isfinite(raw).all():
            raise ValueError("Intensités NaN/Inf dans le cube.")
        with self.backend.reuse_features():
            self._frames = {axis: CubeFrames(raw, axis, self.window) for axis in self.options.axes}
            try:
                self._process(raw, cube, cube_index)
            finally:
                self._frames.clear()

    def _process(self, raw: np.ndarray, cube: Crop, cube_index: int) -> None:
        self.attempts = 0
        initial_only = cube_index < initialization_count(self.memory.region, self.options)
        phase = "initialization" if initial_only else "exploration"
        known = self.memory.labels(cube)
        known_anchors = {axis: set() for axis in self.options.axes}
        for oid in (int(value) for value in np.unique(known) if value):
            object_mask = known == oid
            for axis in self.options.axes:
                _, anchor, _ = best_seed(object_mask, (axis,))
                known_anchors[axis].add(anchor)
            axis, anchor, seed = best_seed(object_mask, self.options.axes)
            candidate = self._candidate(raw, axis, anchor, seed)
            self.memory.observe(candidate, cube, cube_index,
                                {"kind": "memory", "axis": axis, "anchor_local": anchor, "phase": phase},
                                preferred_id=oid)
        for axis in (("z",) if initial_only else self.options.axes):
            frames = self._frames[axis]
            # Un masque hérité peut être partiel : redécouvrir aussi sur ses ancrages.
            anchors = ({0} if initial_only else
                       set(anchor_indices(len(frames), self.options.anchor_stride)) | known_anchors[axis])
            for anchor in sorted(anchors):
                labels = oriented(self.memory.labels(cube), axis)[anchor]
                proposals = self._discover(frames[anchor], frames.planes[anchor], labels)
                for mask, score in proposals:
                    labels = oriented(self.memory.labels(cube), axis)[anchor]
                    if self._known_seed(mask, labels) is not None:
                        continue
                    candidate = self._candidate(raw, axis, anchor, mask)
                    self.memory.observe(candidate, cube, cube_index,
                                        {"kind": "discovery", "axis": axis,
                                         "anchor_local": anchor, "score": score, "phase": phase})
        self.memory.finish_cube(cube, cube_index)
