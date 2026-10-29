"""Adaptateur SAM2.1 vidéo. Modèle officiel, chargement TIFF local."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from ..contracts import PredictionFrame
from .sam2_state import init_from_frames
from .tensor_frames import TensorFrames
from .torch_context import inference_context


class Sam2Backend:
    def __init__(self, checkpoint: str, model_config: str, device: str = "cuda",
                 precision: str = "float32", offload_state: bool = True,
                 cache_size: int = 2, apply_postprocessing: bool = False, *, predictor=None):
        self.device, self.precision = device, precision
        self.offload_state, self.cache_size = offload_state, cache_size
        self.info = {"name": "sam2", "checkpoint": checkpoint, "model_config": model_config,
                     "device": device, "precision": precision, "offload_state": offload_state,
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

    def propagate(self, frames, prompts, anchor, reverse):
        images = TensorFrames(frames, self.predictor.image_size,
                              (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), self.cache_size)
        state = None
        try:
            with inference_context(self.device, self.precision):
                state = init_from_frames(self.predictor, images, *frames.shape[1:], self.offload_state)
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
            if state is not None:
                state.clear()
            images.clear()

    def close(self):
        self.predictor = None
