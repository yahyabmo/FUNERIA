"""Contrats échangés entre lecture, prompts, backends et stockage."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol
import numpy as np
from .geometry import Crop


@dataclass(frozen=True)
class VolumeSpec:
    path: Path
    axes: str
    shape_zyx: tuple[int, int, int]
    series: int = 0


@dataclass(frozen=True)
class Episode:
    episode_id: str
    specimen_id: str
    volume_id: str
    split: str
    image: VolumeSpec
    crop: Crop
    anchor_z: int
    prompts_path: Path
    manifest_path: Path
    annotation: dict | None
    spacing_zyx: tuple[float, float, float] | None = None
    unit: str | None = None


@dataclass(frozen=True)
class Prompt:
    object_id: int
    z: int                         # Index LOCAL du clip ; source globale archivée à part.
    origin: str
    points: np.ndarray | None = None  # XY locaux en pixels, pas après resize.
    labels: np.ndarray | None = None
    box: np.ndarray | None = None
    mask: np.ndarray | None = None    # Seulement le masque 2D autorisé comme support.
    action: str = "initialize"


@dataclass(frozen=True)
class PredictionFrame:
    index: int                     # Index LOCAL, reconverti par le stockage.
    object_ids: tuple[int, ...]
    logits: np.ndarray             # float32 [objets, H, W] à la résolution du crop.


class FrameSource(Protocol):
    shape: tuple[int, int, int]
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> np.ndarray: ...  # uint8 HWC RGB


class Backend(Protocol):
    def propagate(self, frames: FrameSource, prompts: list[Prompt], anchor: int,
                  reverse: bool) -> Iterator[PredictionFrame]: ...
    def describe(self) -> dict: ...
    def close(self) -> None: ...
