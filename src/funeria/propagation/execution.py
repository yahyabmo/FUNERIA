"""Extension du runner : propagation, demandes, replay et diagnostics sur le même volume."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time
import numpy as np
from ..contracts import PredictionFrame
from ..io.json_utils import write_json
from .config import normalize_protocol
from .diagnostics import cycle_pairs, geometric_rows, measure_cycles, write_rows
from .requests import annotation_responses, eligible_requests, select_requests
from .streams import FLOOR, initializations, propagate_into


def run_protocol(backend, frames, prompts, episode, cfg, store, output: Path) -> dict:
    protocol = normalize_protocol(cfg["protocol"])
    threshold = store.threshold
    if threshold <= FLOOR:
        raise ValueError("Seuil incompatible avec le remplissage des objets non initialisés.")
    initial = initializations(prompts)
    ids = tuple(sorted(initial))
    fixed = [p for p in prompts if p.action == "correct"]
    if fixed and protocol["corrections"] != "none":
        raise ValueError("Ne pas mélanger corrections du fichier et budget généré.")
    for z in protocol["holdout_z"]:
        episode.crop.local_z(z)
    if any(p.z + episode.crop.z[0] in protocol["holdout_z"] for p in prompts):
        raise ValueError("Un prompt utilise une coupe holdout.")
    if not protocol["oracle"] and any(p.origin == "simulated_from_gt" for p in prompts):
        raise ValueError("Un prompt GT ne peut pas être présenté comme non-oracle.")
    eligible = eligible_requests(initial, len(frames), protocol, episode.crop.z[0])
    pairs = cycle_pairs(eligible, len(frames), protocol) if protocol["cycle_distance"] else []
    costs, records, pilot_cycles = {}, [], []
    adaptive = protocol["corrections"].startswith("adaptive")
    with tempfile.TemporaryDirectory(prefix=".protocol-", dir=output) as temporary:
        shape = (len(ids), *frames.shape)
        scores = np.lib.format.open_memmap(Path(temporary) / "scores.npy", mode="w+",
                                          dtype=np.float32, shape=shape)
        try:
            if adaptive:
                started = time.perf_counter()
                propagate_into(backend, frames, list(initial.values()), protocol, scores)
                costs["pilot_s"] = time.perf_counter() - started
                write_rows(output / "pilot_geometry.csv",
                           geometric_rows(scores, ids, episode.crop.z[0], threshold),
                           ("object_id", "z", "area"))
                if protocol["corrections"] == "adaptive_cycle":
                    started = time.perf_counter()
                    pilot_cycles = measure_cycles(backend, frames, scores, ids, pairs, protocol, threshold)
                    costs["pilot_cycles_s"] = time.perf_counter() - started
            requests = select_requests(eligible, initial, protocol, scores if adaptive else None,
                                       ids, threshold, pilot_cycles)
            request_log = {
                "status": "awaiting_responses",
                "budget_unit": "one_object_slice_request_including_not_visible_or_unboxable",
                "selection_uses_gt": False, "responses_use_gt": protocol["oracle"],
                "strategy": protocol["corrections"], "seed": protocol["seed"],
                "eligible_count": len(eligible), "cycle_candidate_count": len(pairs),
                "requests": [{"object_id": oid, "z": z + episode.crop.z[0], "action": "correct"}
                             for oid, z in requests]}
            write_json(output / "annotation_requests.json", request_log)
            started = time.perf_counter()
            corrections, records = annotation_responses(episode, requests, protocol) if requests else ([], [])
            costs["annotation_response_s"] = time.perf_counter() - started
            write_json(output / "annotation_requests.json", {**request_log, "status": "answered", "requests": records})
            started = time.perf_counter()
            events = prompts + corrections
            coverage = propagate_into(backend, frames, events, protocol, scores)
            costs["final_propagation_s"] = time.perf_counter() - started
            rows = geometric_rows(scores, ids, episode.crop.z[0], threshold)
            write_rows(output / "geometry_slices.csv", rows, ("object_id", "z", "area"))
            started = time.perf_counter()
            cycles = measure_cycles(backend, frames, scores, ids, pairs, protocol, threshold)
            costs["diagnostic_cycles_s"] = time.perf_counter() - started
            for group, filename in ((cycles, "cycle_consistency.csv"), (pilot_cycles, "pilot_cycles.csv")):
                for row in group:
                    row["start"] += episode.crop.z[0]
                    row["end"] += episode.crop.z[0]
                write_rows(output / filename, group, ("object_id", "start", "end", "status", "dice"))
            empty_count = 0
            for z in range(len(frames)):
                empty_count += sum(not (scores[i, z] > threshold).any() for i in range(len(ids)))
                store.write(PredictionFrame(z, ids, scores[:, z]))
        finally:
            scores._mmap.close()
    support = sorted({p.z + episode.crop.z[0] for p in events} | {r["z"] for r in records})
    summary = {"protocol": protocol, "coverage": coverage, "costs": costs,
               "initialization_count": len(initial), "fixed_correction_count": len(fixed),
               "requested_corrections": len(records), "applied_boxes": len(corrections),
               "annotation_requests_total": len(initial)+len(fixed)+len(records),
               "initialization_points": sum(len(p.points) if p.points is not None else 0 for p in initial.values()),
               "initialization_boxes": sum(p.box is not None for p in initial.values()),
               "initialization_masks": sum(p.mask is not None for p in initial.values()),
               "human_annotation_seconds": None,
               "annotation_time_is_simulation_not_human_time": protocol["oracle"],
               "adaptive_mode": "offline_single_round_pilot_then_independent_replay" if adaptive else None,
               "cycle_pairs_measured": sum(r["status"] == "measured" for r in cycles),
               "cycle_dice_mean": _mean([r["dice"] for r in cycles if r["dice"] is not None]),
               "empty_prediction_slices": int(empty_count),
               "mean_centroid_displacement_pixels": _mean(
                   [r["centroid_displacement_pixels"] for r in rows if r["centroid_displacement_pixels"] is not None]),
               "support_z": support, "primary_subset": "holdout" if protocol["holdout_z"] else "query",
               "initial_prompt_signature": sha256(json.dumps([
                   {"id": p.object_id, "z": p.z, "origin": p.origin, "points": _array(p.points),
                    "box": _array(p.box), "labels": _array(p.labels),
                    "mask_sha256": sha256(p.mask.tobytes()).hexdigest() if p.mask is not None else None}
                   for p in initial.values()], sort_keys=True).encode()).hexdigest()}
    write_json(output / "protocol_summary.json", summary)
    return {"support_z": support, "holdout_z": protocol["holdout_z"], "protocol": protocol,
            "propagation_coverage": coverage}


def _mean(values):
    return float(np.mean(values)) if values else None


def _array(value):
    return value.tolist() if value is not None else None
