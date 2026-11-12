"""Frontière privée SAM2, isolée pour révision facile.

Initialise les clés du predictor consulté le 11-10-2026, sans remplacer un
chargeur global et sans transformer le TIFF en JPEG. Voir docs/SOURCES.md.
Ce contrat interne doit être revérifié après une mise à jour de SAM2.
"""
from __future__ import annotations
from collections import OrderedDict
from .sam2_features import Sam2FeatureBank, Sam2FeatureCache


def float32_memory_attention(_module, args, kwargs):
    """SAM2 stocke la mémoire en BF16 ; sans pointeur d'objet concaténé, fp32 échoue."""
    if "memory" not in kwargs:
        return None
    return args, {**kwargs, "memory": kwargs["memory"].float()}


def init_from_frames(predictor, images, height: int, width: int, offload_state: bool, *,
                     prefetch_features: bool = False, reverse: bool = False, feature_stream=None,
                     shared_features: Sam2FeatureBank | None = None):
    import torch
    state = {"images": images, "num_frames": len(images), "video_height": height,
             "video_width": width, "offload_video_to_cpu": True,
             "offload_state_to_cpu": offload_state, "device": predictor.device,
             "storage_device": torch.device("cpu") if offload_state else predictor.device,
             "obj_ids": [], "obj_id_to_idx": OrderedDict(), "obj_idx_to_id": OrderedDict()}
    for name in ("point_inputs_per_obj", "mask_inputs_per_obj", "cached_features", "constants",
                 "output_dict_per_obj", "temp_output_dict_per_obj", "frames_tracked_per_obj"):
        state[name] = {}
    if shared_features is not None:
        state["cached_features"] = Sam2FeatureCache(
            predictor, images, {}, reverse=reverse, stream=feature_stream,
            shared=shared_features, prefetch=prefetch_features)
    try:
        predictor._get_image_feature(state, frame_idx=0, batch_size=1)
        if prefetch_features and shared_features is None:
            state["cached_features"] = Sam2FeatureCache(
                predictor, images, state["cached_features"], reverse=reverse, stream=feature_stream)
        return state
    except BaseException:
        clear_state(state)
        raise


def clear_state(state: dict) -> None:
    try:
        state["cached_features"].clear()
    finally:
        state.clear()
