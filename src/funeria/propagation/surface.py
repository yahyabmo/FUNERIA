"""ASSD sur surfaces discrètes ; aucune distance physique sans espacement déclaré."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def assd(pred, truth, spacing=None, valid=None, max_voxels=8_000_000):
    if pred.shape != truth.shape or pred.dtype != bool or truth.dtype != bool:
        raise ValueError("ASSD : masques booléens alignés requis.")
    if valid is not None and not valid.all():
        return {"assd": None, "assd_status": "partial_validity"}
    if pred.size > max_voxels:
        return {"assd": None, "assd_status": "voxel_limit"}
    if not pred.any() or not truth.any():
        return {"assd": 0. if not pred.any() and not truth.any() else None,
                "assd_status": "both_empty" if not pred.any() and not truth.any() else "one_empty"}
    a = pred & ~binary_erosion(pred)
    b = truth & ~binary_erosion(truth)
    ab = distance_transform_edt(~b, sampling=spacing)[a]
    ba = distance_transform_edt(~a, sampling=spacing)[b]
    return {"assd": float((ab.sum()+ba.sum())/(len(ab)+len(ba))), "assd_status": "measured"}
