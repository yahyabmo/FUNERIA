"""Adaptateur SAM2.1 vidéo. Modèle officiel, chargement TIFF local."""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import warnings
import numpy as np
from ..contracts import PredictionFrame
from .sam2_features import Sam2FeatureBank
from .sam2_state import clear_state, float32_memory_attention, init_from_frames
from .tensor_frames import TensorFrames
from .torch_context import inference_context


def use_math_attention(module, chunk: int = 1024) -> None:
    """Attention memoire fp32 par blocs de requetes (cuBLAS + softmax), memoire bornee.

    Meme arithmetique fp32 que le noyau mem-efficient par defaut, lent pour la tete
    de dimension 256 de l'attention memoire ; seul l'ordre des sommations differe.
    Aucun TF32/bf16 n'est active ici.
    """
    import torch
    import torch.nn.functional as functional
    import sam2.modeling.sam.transformer as transformer

    def attention(q, k, v, dropout_p=0.0, **kwargs):
        if dropout_p or kwargs or q.dtype != torch.float32:
            return functional.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, **kwargs)
        out = q.new_empty((*q.shape[:-1], v.shape[-1]))
        keys = k.transpose(-1, -2)
        scale = q.shape[-1] ** -0.5
        for start in range(0, q.shape[-2], chunk):
            scores = torch.matmul(q[..., start:start + chunk, :] * scale, keys)
            torch.matmul(scores.softmax(-1), v, out=out[..., start:start + chunk, :])
        return out

    class Functional:
        scaled_dot_product_attention = staticmethod(attention)

        def __getattr__(self, name):
            return getattr(functional, name)

    forward = module.forward

    def math_forward(*args, **kwargs):
        previous, transformer.F = transformer.F, Functional()
        try:
            return forward(*args, **kwargs)
        finally:
            transformer.F = previous

    module.forward = math_forward


class Sam2Backend:
    def __init__(self, checkpoint: str, model_config: str, device: str = "cuda",
                 precision: str = "float32", offload_state: bool = True,
                 cache_size: int = 2, apply_postprocessing: bool = False, *,
                 prefetch_features: bool = False, shared_feature_cache_mb: int = 0,
                 memory_attention_kernel: str = "default", predictor=None):
        if memory_attention_kernel not in ("default", "math"):
            raise ValueError("memory_attention_kernel doit etre default ou math.")
        if type(prefetch_features) is not bool:
            raise ValueError("prefetch_features doit etre booleen.")
        if type(shared_feature_cache_mb) is not int or shared_feature_cache_mb < 0:
            raise ValueError("shared_feature_cache_mb doit etre un entier >= 0 (Mio).")
        self.device, self.precision = device, precision
        self.offload_state, self.cache_size = offload_state, cache_size
        self.prefetch_features = prefetch_features and device.startswith("cuda")
        self.shared_feature_cache_mb = shared_feature_cache_mb if device.startswith("cuda") else 0
        self._feature_bank = None
        self._feature_stats = dict(scopes=0, hits=0, encodes=0, peak_bytes=0)
        self._feature_stream = None
        if shared_feature_cache_mb and not self.shared_feature_cache_mb:
            warnings.warn("shared_feature_cache_mb est inactif sur CPU ; calcul SAM2 habituel.",
                          RuntimeWarning, stacklevel=2)
        if prefetch_features and not self.prefetch_features:
            warnings.warn("prefetch_features est inactif sur CPU ; calcul SAM2 habituel.",
                          RuntimeWarning, stacklevel=2)
        self.info = {"name": "sam2", "checkpoint": checkpoint, "model_config": model_config,
                     "device": device, "precision": precision, "offload_state": offload_state,
                     "cache_size": cache_size, "prefetch_features": self.prefetch_features,
                     "shared_feature_cache_mb": self.shared_feature_cache_mb,
                     "apply_postprocessing": apply_postprocessing,
                     "memory_attention_kernel": memory_attention_kernel,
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
        if memory_attention_kernel == "math":
            use_math_attention(predictor.memory_attention)
        self._memory_dtype_hook = (
            predictor.memory_attention.register_forward_pre_hook(
                float32_memory_attention, with_kwargs=True)
            if precision == "float32" and hasattr(predictor, "memory_attention") else None)

    def describe(self):
        return {**self.info, "shared_feature_cache": self._feature_stats.copy()}

    @contextmanager
    def reuse_features(self):
        """Share only image features of identical, immutable FrameSource instances."""
        if self._feature_bank is not None:
            raise RuntimeError("Une portee de cache SAM2 est deja active.")
        if not self.shared_feature_cache_mb:
            yield
            return
        bank = Sam2FeatureBank(self.shared_feature_cache_mb * 1024 ** 2)
        self._feature_bank = bank
        try:
            yield
        finally:
            self._feature_stats["scopes"] += 1
            for key in ("hits", "encodes"):
                self._feature_stats[key] += getattr(bank, key)
            self._feature_stats["peak_bytes"] = max(self._feature_stats["peak_bytes"], bank.bytes)
            try:
                if self._feature_stream is not None:
                    self._feature_stream.synchronize()
            finally:
                bank.clear()
                self._feature_bank = None

    def session(self, frames):
        from .sam2_session import Sam2Session
        return Sam2Session(self, frames)

    def feature_stream(self):
        if (self.prefetch_features or self._feature_bank is not None) and self._feature_stream is None:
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
                                         feature_stream=self.feature_stream(),
                                         shared_features=self._feature_bank)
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
        if getattr(self, "_memory_dtype_hook", None) is not None:
            self._memory_dtype_hook.remove()
            self._memory_dtype_hook = None
        try:
            if self._feature_stream is not None:
                self._feature_stream.synchronize()
        finally:
            if self._feature_bank is not None:
                self._feature_bank.clear()
                self._feature_bank = None
            self._feature_stream = None
            self.predictor = None
