"""Un seul modèle SAM2, partagé entre découverte image et propagation vidéo."""
from __future__ import annotations
from contextlib import AbstractContextManager
from typing import Generator, Protocol
import numpy as np
from ..backends.sam2_automatic import Sam2AutomaticBackend
from ..backends.sam2_backend import Sam2Backend
from ..contracts import FrameSource, PredictionFrame, Prompt


class CubeBackend(Protocol):
    def reuse_features(self) -> AbstractContextManager: ...
    def proposals(self, rgb: np.ndarray, raw: np.ndarray
                  ) -> Generator[tuple[np.ndarray, float], None, None]: ...
    def propagate(self, frames: FrameSource, prompts: list[Prompt], anchor: int,
                  reverse: bool) -> Generator[PredictionFrame, None, None]: ...


class CubeSam2:
    def __init__(self, backend: dict, discovery: dict):
        settings = dict(backend)
        if settings.pop("name") != "sam2":
            raise ValueError("Le mode cubes requiert backend.name=sam2.")
        self.video = Sam2Backend(**settings)
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self.discovery = Sam2AutomaticBackend(
                checkpoint=settings["checkpoint"], model_config=settings["model_config"],
                device=self.video.device, precision=self.video.precision,
                predictor=SAM2ImagePredictor(self.video.predictor), **discovery)
        except BaseException:
            self.video.close()
            raise

    def proposals(self, rgb: np.ndarray, raw: np.ndarray
                  ) -> Generator[tuple[np.ndarray, float], None, None]:
        yield from self.discovery.proposals(rgb, raw)

    def reuse_features(self) -> AbstractContextManager:
        return self.video.reuse_features()

    def propagate(self, frames: FrameSource, prompts: list[Prompt], anchor: int,
                  reverse: bool) -> Generator[PredictionFrame, None, None]:
        yield from self.video.propagate(frames, prompts, anchor, reverse)

    def describe(self) -> dict:
        return {"video": self.video.describe(), "discovery": self.discovery.describe(),
                "shared_model": True, "cross_cube_memory": "global_masks_not_sam_attention"}

    def close(self) -> None:
        self.discovery.close()
        self.video.close()
