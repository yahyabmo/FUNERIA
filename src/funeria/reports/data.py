"""Lire les résultats, sans relancer un modèle ni recalculer les scores sauvegardés."""
from __future__ import annotations
import csv
from dataclasses import dataclass, field
from pathlib import Path
from ..io.json_utils import read_document


def optional_json(root: Path, name: str) -> dict:
    path = root / name
    return read_document(path) if path.is_file() else {}


def read_csv(root: Path, name: str) -> list[dict]:
    path = root / name
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    return None if value in (None, "") else float(value)


@dataclass
class Result:
    root: Path
    name: str
    status: str
    error: str | None = None
    group: str | None = None
    metrics: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    protocol: dict = field(default_factory=dict)
    instances: dict = field(default_factory=dict)
    backend: dict = field(default_factory=dict)
    resources: dict = field(default_factory=dict)
    slices: list[dict] = field(default_factory=list)

    @property
    def primary(self):
        return self.metrics.get("primary_subset", "query")

    @property
    def scores(self):
        return self.metrics.get("subsets", {}).get(self.primary, {}).get("union", {})

    def is_primary(self, row: dict) -> bool:
        if self.primary == "holdout":
            return int(row["z"]) in self.meta.get("holdout_z", [])
        return self.primary == "all" or row["subset"] == self.primary

    def worst(self, count: int) -> list[dict]:
        candidates = [r for r in self.slices if r["target"] == "union" and self.is_primary(r)
                      and number(r.get("dice")) is not None and number(r.get("evaluated_voxels"))
                      and r.get("both_empty", "").lower() != "true"]
        return sorted(candidates, key=lambda r: (float(r["dice"]), int(r["z"])))[:count]


def load_result(root: Path, name: str, status: str | None = None,
                error: str | None = None, group: str | None = None) -> Result:
    state = optional_json(root, "run_status.json")
    result = Result(root, name, state.get("status", status or "missing"),
                    state.get("message", error), group)
    if status == "failed":
        result.status = "failed"
    if result.status != "completed":
        return result
    if not state:
        raise ValueError(f"Run annoncée terminée mais statut absent : {root}")
    result.meta = read_document(root / "predictions/metadata.json")
    if result.meta.get("complete") is not True:
        raise ValueError(f"Prédictions incomplètes : {root}")
    result.metrics = read_document(root / "metrics_3d.json")
    result.backend = read_document(root / "backend.json")
    result.protocol = optional_json(root, "protocol_summary.json")
    result.instances = optional_json(root, "instance_metrics.json")
    result.resources = optional_json(root, "resources.json")
    result.slices = read_csv(root, "metrics_slices.csv")
    if result.metrics.get("status") == "evaluated" and not result.slices:
        raise ValueError(f"Métriques par coupe absentes : {root}")
    return result


def resolve_source(path: Path, latest: bool = False) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Dossier de résultats absent : {path}")
    if latest:
        candidates = [p for p in path.iterdir() if p.is_dir() and
                      any((p / name).is_file() for name in ("campaign_status.json", "run_status.json"))]
        if not candidates:
            raise ValueError(f"Aucune campagne/run trouvée dans {path}.")
        path = max(candidates, key=lambda p: (
            max((p / n).stat().st_mtime_ns for n in ("campaign_status.json", "run_status.json")
                if (p / n).is_file()), p.name))
    return path


def collect(source: Path) -> tuple[list[Result], dict]:
    if (source / "campaign_status.json").is_file():
        status = read_document(source / "campaign_status.json")
        document = optional_json(source, "summary.json")
        rows = document.get("runs", [])
        results = []
        for row in rows:
            # Rebase les chemins archivés si toute la campagne a été déplacée.
            child = source / Path(row["directory"]).name
            results.append(load_result(child / "run", row["name"], row["status"],
                                       row.get("error"), row.get("comparison_key")))
        return results, status
    if (source / "experiment_status.json").is_file():
        status = read_document(source / "experiment_status.json")
        return [load_result(source / "run", source.name, status["status"], status.get("error"))], status
    if (source / "run_status.json").is_file():
        result = load_result(source, source.parent.name if source.name == "run" else source.name)
        return [result], {"status": result.status}
    raise ValueError("Indiquer un dossier de campagne, d'expérience ou de run ; utiliser --latest pour leur parent.")


def preview_indices(result: Result, count: int) -> list[int]:
    worst = result.worst(count)
    if worst:
        return [int(r["z"]) for r in worst]
    start, end = result.meta["crop_bounds"]["z"]
    n = min(count, end-start)
    return sorted({start + round(i*(end-start-1)/max(n-1, 1)) for i in range(n)})
