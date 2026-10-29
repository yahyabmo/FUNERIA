"""Comparabilité et agrégats descriptifs, sans fusionner volumes ou régions."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from ..io.json_utils import read_document, write_json


def _read(root: Path, name: str):
    path = root / name
    return read_document(path) if path.is_file() else {}


def temporal_columns(root: Path) -> dict:
    summary = _read(root, "protocol_summary.json")
    cfg = summary.get("protocol", {})
    instances = _read(root, "instance_metrics.json")
    metrics = _read(root, "metrics_3d.json")
    primary = metrics.get("primary_subset", "query")
    union = metrics.get("subsets", {}).get(primary, {}).get("union", {})
    manifest = _read(root, "manifest_snapshot.json")
    provenance = _read(root, "provenance.json")
    comparison = {
        "volume_id": manifest.get("volume_id"), "image": provenance.get("files", {}).get("image"),
        "crop": manifest.get("crop"), "annotation": manifest.get("annotation"),
        "preprocessing": _read(root, "preprocessing.json"),
        "backend": _read(root, "backend.json"),
        "checkpoint": provenance.get("files", {}).get("checkpoint"),
        "sources": provenance.get("funeria_sources_sha256"),
        "holdout": cfg.get("holdout_z"), "oracle": cfg.get("oracle"),
        "initial_prompts": summary.get("initial_prompt_signature"),
        "budget": cfg.get("budget"), "fixed_corrections": summary.get("fixed_correction_count"),
    }
    key = sha256(json.dumps(comparison, sort_keys=True).encode()).hexdigest() if summary else None
    condition = {k: cfg.get(k) for k in ("initialization", "direction", "method", "corrections",
                                        "period", "cycle_distance", "cycle_stride", "cycle_max_pairs")}
    return {"protocol_enabled": bool(summary), "protocol_seed": cfg.get("seed"),
            "protocol_condition": json.dumps(condition, sort_keys=True) if summary else None,
            "oracle": cfg.get("oracle"), "comparison_key": key, "primary_subset": primary,
            "primary_dice": union.get("dice"), "primary_iou": union.get("iou"),
            "object_recall": instances.get("object_recall"),
            "false_positive_tracks": instances.get("false_positive_tracks"),
            "small_object_recall": instances.get("small_object_recall"),
            "identity_confusion_slices": sum(o["identity_confusion_slices"] for o in instances.get("objects", []))
            if instances.get("status") == "evaluated" else None,
            "initialization_count": summary.get("initialization_count"),
            "requested_corrections": summary.get("requested_corrections"),
            "annotation_requests_total": summary.get("annotation_requests_total"),
            "applied_boxes": summary.get("applied_boxes"),
            "cycle_dice_mean": summary.get("cycle_dice_mean"),
            "protocol_compute_s": sum(v for k, v in summary.get("costs", {}).items()
                                      if k != "annotation_response_s"),
            "rss_peak_bytes": _read(root, "resources.json").get("peak_rss_sampled_bytes"),
            "wall_seconds": _read(root, "resources.json").get("wall_seconds")}


def write_aggregates(directory: Path, rows: list[dict]):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "completed" and row.get("protocol_enabled"):
            groups[row["comparison_key"], row["protocol_condition"]].append(row)
    results = []
    for (key, condition), members in groups.items():
        scores = {}
        for name in ("primary_dice", "primary_iou", "object_recall", "small_object_recall",
                     "false_positive_tracks", "identity_confusion_slices", "cycle_dice_mean", "protocol_compute_s"):
            values = [r[name] for r in members if r[name] is not None]
            scores[name] = {"n": len(values), "mean": float(np.mean(values)) if values else None,
                            "std_population": float(np.std(values)) if values else None}
        results.append({"comparison_key": key, "condition": json.loads(condition), "n_runs": len(members),
                        "seeds": sorted({r["protocol_seed"] for r in members}), "metrics": scores})
    write_json(directory / "aggregates.json", {"groups": results, "note":
        "Statistiques descriptives par volume/région/protocole compatible. Les graines ne sont pas des urnes indépendantes."})
