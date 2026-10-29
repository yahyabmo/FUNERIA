"""Diagnostics fondés exclusivement sur les prédictions, jamais sur les annotations."""
import csv
from pathlib import Path
import numpy as np
from ..contracts import Prompt
from ..metrics import confusion


def geometry(previous: np.ndarray, current: np.ndarray) -> dict:
    a, b = int(previous.sum()), int(current.sum())
    displacement = None
    if a and b:
        displacement = float(np.linalg.norm(np.argwhere(previous).mean(0) - np.argwhere(current).mean(0)))
    return {"previous_area": a, "area": b, "area_change": abs(a-b)/max(a, b, 1),
            "centroid_displacement_pixels": displacement,
            "adjacent_iou": confusion(previous, current).scores()["iou"] if a or b else None,
            "empty_prediction": b == 0}


def write_rows(path: Path, rows: list[dict], fields=()):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else list(fields))
        writer.writeheader()
        writer.writerows(rows)


def geometric_rows(scores, ids, offset, threshold):
    rows = []
    for i, oid in enumerate(ids):
        for z in range(1, scores.shape[1]):
            rows.append({"object_id": oid, "z": z+offset,
                         **geometry(scores[i, z-1] > threshold, scores[i, z] > threshold)})
    return rows


def endpoint(backend, frames, oid, start, end, mask, threshold):
    prompt = Prompt(oid, start, "prediction", mask=mask.copy())
    stream = backend.propagate(frames, [prompt], start, end < start)
    try:
        for frame in stream:
            if frame.index == end:
                if frame.object_ids != (oid,):
                    raise RuntimeError("Cycle : identité modifiée par le backend.")
                return frame.logits[0] > threshold
        raise RuntimeError("Cycle : endpoint non atteint.")
    finally:
        stream.close()


def cycle(backend, frames, oid, start, end, source, threshold=0.0) -> dict:
    result = {"object_id": oid, "start": start, "end": end,
              "source_area": int(source.sum()), "endpoint_area": None, "return_area": None,
              "dice": None, "iou": None, "status": "empty_source"}
    if not source.any():
        return result
    predicted = endpoint(backend, frames, oid, start, end, source, threshold)
    result["endpoint_area"] = int(predicted.sum())
    if not predicted.any():
        result["status"] = "empty_endpoint"
        return result
    # Nouvelle session, SEUL le masque prédit à l'extrémité sert de support inverse.
    returned = endpoint(backend, frames, oid, end, start, predicted, threshold)
    values = confusion(source, returned).scores()
    result.update(status="measured", return_area=int(returned.sum()),
                  dice=values["dice"], iou=values["iou"])
    return result


def cycle_pairs(eligible: list[tuple[int, int]], depth: int, cfg: dict):
    pairs = [(oid, z) for oid, z in eligible
             if z % cfg["cycle_stride"] == 0 and z + cfg["cycle_distance"] < depth]
    if len(pairs) > cfg["cycle_max_pairs"]:
        indices = np.random.default_rng(cfg["seed"]).choice(len(pairs), cfg["cycle_max_pairs"], replace=False)
        pairs = [pairs[i] for i in sorted(indices)]
    return pairs


def measure_cycles(backend, frames, scores, ids, pairs, cfg, threshold):
    return [cycle(backend, frames, oid, z, z + cfg["cycle_distance"],
                  scores[ids.index(oid), z] > threshold, threshold) for oid, z in pairs]
