"""Une ligne par expérience ; aucun mélange statistique de cibles/régions différentes."""
from __future__ import annotations
import csv
from pathlib import Path
from ..io.json_utils import read_document, write_json
from .temporal_reporting import temporal_columns, write_aggregates


def summary_row(directory: Path, name: str, status: str, error: str | None = None) -> dict:
    plan_file, metrics_file = directory / "plan.json", directory / "run/metrics_3d.json"
    plan = read_document(plan_file) if plan_file.exists() else {}
    metrics = read_document(metrics_file) if metrics_file.exists() else {}
    scores = metrics.get("subsets", {}).get("query", {}).get("union", {})
    return {"name": name, "status": status, "directory": str(directory),
            "workflow": plan.get("workflow", "guided"),
            "shape_zyx": plan.get("shape_zyx"), "anchor_z": plan.get("anchor_z"),
            "requested_objects": plan.get("requested_objects"), "object_count": plan.get("object_count"),
            "selected_ids": plan.get("selected_ids"), "backend": plan.get("engine_name"),
            "prompt_signature": plan.get("prompt_signature_sha256"),
            "estimated_output_gb": plan.get("estimate", {}).get("dense_output_gb"),
            "evaluation_status": metrics.get("status"),
            "query_dice": scores.get("dice"), "query_iou": scores.get("iou"), "error": error,
            **temporal_columns(directory / "run")}


def write_summary(directory: Path, rows: list[dict]) -> None:
    write_aggregates(directory, rows)
    write_json(directory / "summary.json", {"runs": rows,
        "note": "Scores non agrégés. Comparer seulement des protocoles/cibles/régions compatibles."})
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
