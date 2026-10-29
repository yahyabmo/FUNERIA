"""Backend de TEST : seuil + composantes connexes. Ce n'est PAS SAM ni une preuve scientifique."""
from __future__ import annotations
from typing import Iterator
import numpy as np
from scipy import ndimage
from ..contracts import FrameSource, Prompt, PredictionFrame


class ToyBackend:
    def __init__(self, threshold: float = 0.5, max_distance: float = 16.0):
        if not 0 <= threshold <= 1 or max_distance <= 0:
            raise ValueError("Paramètres du backend toy invalides.")
        self.threshold, self.max_distance = threshold, max_distance

    def describe(self) -> dict:
        return {"name": "toy", "purpose": "pipeline_test_only_not_SAM", "threshold": self.threshold,
                "max_distance": self.max_distance}

    def session(self, frames):
        from .toy_session import ToySession
        return ToySession(self, frames)

    def propagate(self, frames: FrameSource, prompts: list[Prompt], anchor: int,
                  reverse: bool) -> Iterator[PredictionFrame]:
        positions = []
        for p in prompts:
            if p.mask is not None and p.mask.any():
                y, x = np.nonzero(p.mask)
                pos = [x.mean(), y.mean()]
            elif p.box is not None:
                pos = (p.box[:2] + p.box[2:]) / 2
            elif p.points is not None and (p.labels == 1).any():
                pos = p.points[p.labels == 1].mean(axis=0)
            else:
                raise ValueError("Toy requiert au moins un point positif, une boîte ou un masque non vide.")
            positions.append(np.asarray(pos))
        indices = range(anchor, -1, -1) if reverse else range(anchor, len(frames))
        for z in indices:
            components, count = ndimage.label(frames[z][..., 0] / 255.0 > self.threshold)
            centers = ndimage.center_of_mass(components > 0, components, list(range(1, count+1)))
            centers = np.asarray(centers, dtype=float).reshape(-1, 2)[:, ::-1]
            logits = np.full((len(prompts), *frames.shape[1:]), -10, dtype=np.float32)
            used = set()
            for i, position in enumerate(positions):
                if not count:
                    continue
                distances = np.linalg.norm(centers-position, axis=1)
                for j in sorted(used):
                    distances[j] = np.inf
                best = int(np.argmin(distances))
                if distances[best] <= self.max_distance:
                    logits[i, components == best+1] = 10
                    positions[i] = centers[best]
                    used.add(best)
            yield PredictionFrame(z, tuple(p.object_id for p in prompts), logits)

    def close(self):
        return None
