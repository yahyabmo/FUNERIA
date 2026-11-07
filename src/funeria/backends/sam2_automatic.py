"""Découverte SAM2 par grille sur chaque coupe, sans état vidéo ni annotation."""
from __future__ import annotations
from pathlib import Path
from typing import Generator
import numpy as np
from .torch_context import inference_context


def point_grid(shape: tuple[int, int], stride: int) -> np.ndarray:
    if type(stride) is not int or stride < 1:
        raise ValueError("Pas de grille entier positif requis.")
    if len(shape) != 2 or any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("Grille de points : hauteur et largeur entieres positives requises.")
    yy, xx = np.meshgrid(np.arange(stride // 2, shape[0], stride),
                         np.arange(stride // 2, shape[1], stride), indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel()))


class Sam2AutomaticBackend:
    def __init__(self, checkpoint: str, model_config: str, device: str = "cuda",
                 precision: str = "float32", grid_stride: int = 32,
                 points_per_batch: int = 25, foreground_threshold: float = 60.0,
                 min_area: int = 0, max_area_ratio: float = 0.05,
                 pred_iou_thresh: float = 0.75, *, predictor=None):
        for name, value, minimum in (("grid_stride", grid_stride, 1),
                                     ("points_per_batch", points_per_batch, 1),
                                     ("min_area", min_area, 0)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} doit être un entier >= {minimum}.")
        for name, value in (("max_area_ratio", max_area_ratio),
                            ("pred_iou_thresh", pred_iou_thresh)):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} doit être dans [0, 1].")
        if max_area_ratio == 0 or not np.isfinite(foreground_threshold):
            raise ValueError("max_area_ratio > 0 et foreground_threshold fini requis.")
        if precision not in ("float32", "bfloat16") or not (
                device == "cpu" or device == "cuda" or device.startswith("cuda:")):
            raise ValueError("Périphérique CPU/CUDA et précision float32/bfloat16 requis.")
        if device == "cpu" and precision != "float32":
            raise ValueError("Sur CPU, utiliser float32.")
        self.device, self.precision = device, precision
        self.grid_stride, self.threshold = grid_stride, foreground_threshold
        self.min_area, self.max_area_ratio = min_area, max_area_ratio
        self.batch_size, self.pred_iou_thresh = points_per_batch, pred_iou_thresh
        self.info = dict(name="sam2_automatic", checkpoint=checkpoint, model_config=model_config,
                         device=device, precision=precision, grid_stride=grid_stride,
                         points_per_batch=points_per_batch, foreground_threshold=foreground_threshold,
                         min_area=min_area, max_area_ratio=max_area_ratio,
                         pred_iou_thresh=pred_iou_thresh, multimask_output=False,
                         stability_filter=False, nms=False,
                         mode="independent_slices_no_tracking", output="binary_union")
        if predictor is None:
            if not checkpoint or not Path(checkpoint).is_file():
                raise FileNotFoundError("Checkpoint SAM2 local requis.")
            try:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
            except ImportError as exc:
                raise RuntimeError("Installer SAM2 selon docs/INSTALLATION.md.") from exc
            model = build_sam2(model_config, checkpoint, device=device, apply_postprocessing=False)
            predictor = SAM2ImagePredictor(model)
        self.predictor = predictor

    def describe(self) -> dict:
        return self.info.copy()

    def segment(self, rgb: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, dict]:
        stats = {}
        union = np.zeros(raw.shape, dtype=bool)
        for mask, _ in self._masks(rgb, raw, stats):
            union |= mask
        stats["foreground_pixels"] = int(union.sum())
        return union, stats

    def proposals(self, rgb: np.ndarray, raw: np.ndarray
                  ) -> Generator[tuple[np.ndarray, float], None, None]:
        """Même découverte que segment(), sans perdre les masques individuels."""
        return self._masks(rgb, raw, {})

    def _masks(self, rgb: np.ndarray, raw: np.ndarray,
               stats: dict) -> Generator[tuple[np.ndarray, float], None, None]:
        if raw.ndim != 2 or not np.isfinite(raw).all():
            raise ValueError("Coupe scalaire 2D finie requise.")
        h, w = raw.shape
        if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3):
            raise ValueError("Image RGB8 sur la même grille que la coupe requise.")
        roi = raw > self.threshold
        points = point_grid((h, w), self.grid_stride)
        points = points[roi[points[:, 1], points[:, 0]]]
        stats.update(points=len(points), proposals=0, kept_masks=0,
                     foreground_pixels=0, roi_pixels=int(roi.sum()))
        if not len(points):
            return
        max_area = int(h * w * self.max_area_ratio)
        try:
            with inference_context(self.device, self.precision):
                self.predictor.set_image(rgb if rgb.flags.writeable else rgb.copy())
                for start in range(0, len(points), self.batch_size):
                    batch = points[start:start + self.batch_size].astype(np.float32)
                    masks, scores, _ = self.predictor.predict(
                        point_coords=batch[:, None, :],
                        point_labels=np.ones((len(batch), 1), dtype=np.int32),
                        multimask_output=False, return_logits=False, normalize_coords=True)
                    if masks.shape == (len(batch), 1, h, w):
                        masks = masks[:, 0]
                    if masks.shape != (len(batch), h, w) or scores.size != len(batch):
                        raise ValueError("SAM2 doit retourner un masque natif et un score par point.")
                    if not np.isin(masks, [0, 1]).all() or not np.isfinite(scores).all():
                        raise ValueError("Masques binaires et scores finis SAM2 requis.")
                    scores = scores.reshape(-1)
                    keep = scores > self.pred_iou_thresh
                    selected = masks[keep]
                    stats["proposals"] += len(selected)
                    for mask, score in zip(selected, scores[keep]):
                        clipped = mask.astype(bool) & roi
                        area = int(clipped.sum())
                        if area > 0 and self.min_area <= area <= max_area:
                            stats["kept_masks"] += 1
                            yield clipped, float(score)
        finally:
            self.predictor.reset_predictor()

    def close(self) -> None:
        self.predictor = None
