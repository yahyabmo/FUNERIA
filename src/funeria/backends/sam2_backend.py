"""Adaptateur SAM2.1 vidéo. Modèle officiel, chargement TIFF local."""
from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
from ..contracts import PredictionFrame
from .sam2_state import clear_state, init_from_frames
from .tensor_frames import TensorFrames
from .torch_context import inference_context


class Sam2Backend:
    def __init__(self, checkpoint: str, model_config: str, device: str = "cuda",
                 precision: str = "float32", offload_state: bool = True,
                 cache_size: int = 2, apply_postprocessing: bool = False, *,
                 prefetch_features: bool = False, predictor=None):
        if type(prefetch_features) is not bool:
            raise ValueError("prefetch_features doit etre booleen.")
        self.device, self.precision = device, precision
        self.offload_state, self.cache_size = offload_state, cache_size
        self.prefetch_features = prefetch_features and device.startswith("cuda")
        self._feature_stream = None
        if prefetch_features and not self.prefetch_features:
            warnings.warn("prefetch_features est inactif sur CPU ; calcul SAM2 habituel.",
                          RuntimeWarning, stacklevel=2)
        self.info = {"name": "sam2", "checkpoint": checkpoint, "model_config": model_config,
                     "device": device, "precision": precision, "offload_state": offload_state,
                     "cache_size": cache_size, "prefetch_features": self.prefetch_features,
                     "apply_postprocessing": apply_postprocessing,
                     "input_transform": "RGB8_PIL_bicubic_ImageNet_mean_std"}
        if predictor is None:
            if not checkpoint or not Path(checkpoint).is_file():
                raise FileNotFoundError("Checkpoint SAM2 local requis (pas de poids aléatoires).")
            try:
                from sam2.build_sam import build_sam2_video_predictor
            except ImportError as exc:
                raise RuntimeError("Installer SAM2 selon docs/INSTALLATION.md.") from exc
            predictor = build_sam2_video_predictor(
                config_file=model_config, ckpt_path=checkpoint, device=device,
                apply_postprocessing=apply_postprocessing, vos_optimized=False)
        self.predictor = predictor
        self.predictor.eval()
        self.info["image_size"] = int(predictor.image_size)

    def describe(self):
        return self.info.copy()

    def session(self, frames):
        from .sam2_session import Sam2Session
        return Sam2Session(self, frames)

    def feature_stream(self):
        if self.prefetch_features and self._feature_stream is None:
            import torch
            self._feature_stream = torch.cuda.Stream(device=self.predictor.device)
        return self._feature_stream

    def propagate(self, frames, prompts, anchor, reverse):
        images = TensorFrames(frames, self.predictor.image_size,
                              (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), self.cache_size)
        state = None
        try:
            with inference_context(self.device, self.precision):
                height, width = frames.shape[1:]
                state = init_from_frames(self.predictor, images, height, width, self.offload_state,
                                         prefetch_features=self.prefetch_features, reverse=reverse,
                                         feature_stream=self.feature_stream())
                for p in prompts:
                    kwargs = dict(inference_state=state, frame_idx=p.z, obj_id=p.object_id)
                    if p.mask is not None:
                        self.predictor.add_new_mask(**kwargs, mask=p.mask)
                    else:
                        self.predictor.add_new_points_or_box(
                            **kwargs, points=p.points, labels=p.labels, box=p.box, normalize_coords=True)
                for index, ids, logits in self.predictor.propagate_in_video(
                        state, start_frame_idx=anchor, max_frame_num_to_track=len(frames), reverse=reverse):
                    arr = logits.detach().float().cpu().numpy()
                    if arr.ndim == 4 and arr.shape[1] == 1:
                        arr = arr[:, 0]
                    yield PredictionFrame(int(index), tuple(int(i) for i in ids), arr.astype(np.float32))
        finally:
            try:
                if state is not None:
                    clear_state(state)
            finally:
                images.clear()

    def close(self):
        try:
            if self._feature_stream is not None:
                self._feature_stream.synchronize()
        finally:
            self._feature_stream = None
            self.predictor = None
