"""SAM3-PVS, et non PCS ni SAM3.1. Adaptateur du tracker de l'exemple officiel."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from ..contracts import PredictionFrame
from .tensor_frames import TensorFrames
from .torch_context import inference_context


class Sam3Backend:
    def __init__(self, checkpoint: str, device: str = "cuda", precision: str = "bfloat16",
                 offload_state: bool = True, cache_size: int = 2, bpe_path: str | None = None,
                 *, predictor=None):
        import torch
        self.device, self.precision = device, precision
        self.offload_state, self.cache_size = offload_state, cache_size
        self.model = None
        self.info = {"name": "sam3_pvs", "checkpoint": checkpoint, "device": device,
                     "precision": precision, "offload_state": offload_state,
                     "input_transform": "RGB8_PIL_bicubic_mean0.5_std0.5",
                     "fill_hole_area": 0, "non_overlap_masks_for_output": False,
                     "max_point_num_in_prompt_enc": 0}
        if predictor is None:
            if device not in ("cuda", "cuda:0") or not torch.cuda.is_available():
                raise RuntimeError("Cet adaptateur SAM3 exige CUDA:0 ; pas de repli CPU implicite.")
            if not checkpoint or not Path(checkpoint).is_file():
                raise FileNotFoundError("Checkpoint SAM3 local requis ; obtenir l'accès officiel d'abord.")
            try:
                from sam3.model_builder import build_sam3_video_model
            except ImportError as exc:
                raise RuntimeError("Installer SAM3 selon docs/INSTALLATION.md.") from exc
            self.model = build_sam3_video_model(checkpoint_path=checkpoint, load_from_HF=False,
                            bpe_path=bpe_path, device=device, compile=False,
                            strict_state_dict_loading=True)
            predictor = self.model.tracker
            predictor.backbone = self.model.detector.backbone
            # Le constructeur amont ouvre un autocast persistant ; on le ferme
            # avant d'utiliser notre propre contexte numérique local.
            ctx = getattr(predictor, "bf16_context", None)
            if ctx is not None:
                ctx.__exit__(None, None, None)
            self.model.eval()
        self.predictor = predictor
        self.predictor.eval()
        self.predictor.fill_hole_area = 0
        self.predictor.non_overlap_masks_for_output = False
        self.predictor.max_point_num_in_prompt_enc = 0
        self.predictor.always_start_from_first_ann_frame = False
        self.info["image_size"] = int(predictor.image_size)

    def describe(self):
        return self.info.copy()

    def propagate(self, frames, prompts, anchor, reverse):
        import torch
        images = TensorFrames(frames, self.predictor.image_size,
                              (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), self.cache_size)
        state = None
        try:
            with inference_context(self.device, self.precision):
                h, w = frames.shape[1:]
                # Cette API amont autorise une initialisation par dimensions.
                state = self.predictor.init_state(video_height=h, video_width=w, num_frames=len(frames),
                            offload_video_to_cpu=True, offload_state_to_cpu=self.offload_state)
                state["images"] = images
                state["storage_device"] = torch.device("cpu" if self.offload_state else self.device)
                for p in prompts:
                    kwargs = dict(inference_state=state, frame_idx=p.z, obj_id=p.object_id)
                    if p.mask is not None:
                        self.predictor.add_new_mask(**kwargs, mask=torch.from_numpy(p.mask.copy()))
                    else:
                        pts = p.points / np.array([w, h], np.float32) if p.points is not None else None
                        box = p.box / np.array([w, h, w, h], np.float32) if p.box is not None else None
                        # np.ndarray évite la répétition de liste lors de box * image_size dans SAM3.
                        self.predictor.add_new_points_or_box(**kwargs, points=pts, labels=p.labels,
                                                            box=box, rel_coordinates=True)
                outputs = self.predictor.propagate_in_video(state, start_frame_idx=anchor,
                          max_frame_num_to_track=len(frames), reverse=reverse, propagate_preflight=True)
                for index, ids, _low, logits, _presence in outputs:
                    arr = logits.detach().float().cpu().numpy()
                    if arr.ndim == 4 and arr.shape[1] == 1:
                        arr = arr[:, 0]
                    yield PredictionFrame(int(index), tuple(int(i) for i in ids), arr.astype(np.float32))
        finally:
            if state is not None:
                state.clear()
            images.clear()

    def close(self):
        self.predictor = self.model = None
