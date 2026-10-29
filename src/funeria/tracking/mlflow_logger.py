"""MLflow opt-in. Par défaut, aucun fichier n'est envoyé à un service externe."""
from __future__ import annotations
from pathlib import Path


class ExperimentLogger:
    def __init__(self, cfg: dict):
        self.cfg, self.mlflow = cfg, None

    def __enter__(self):
        if self.cfg.get("enabled", False):
            try:
                import mlflow
            except ImportError as exc:
                raise RuntimeError("Installer l'extra tracking, ou désactiver tracking.enabled.") from exc
            self.mlflow = mlflow
            mlflow.set_tracking_uri(self.cfg.get("uri", "file:./mlruns"))
            mlflow.set_experiment(self.cfg.get("experiment", "funeria-v2"))
            mlflow.start_run(run_name=self.cfg.get("run_name"))
        return self

    def log(self, output: Path, metrics: dict, backend: dict):
        if self.mlflow is None:
            return
        self.mlflow.log_params({k: v for k, v in backend.items() if isinstance(v, (str, int, float, bool))})
        if metrics.get("status") == "evaluated":
            primary = metrics.get("primary_subset", "query")
            for name, values in metrics["subsets"][primary].items():
                for key in ("dice", "iou", "precision", "recall"):
                    if values[key] is not None:
                        self.mlflow.log_metric(f"{primary}/{name}/{key}", float(values[key]))
        protocol_file = output / "protocol_summary.json"
        if protocol_file.is_file():
            from ..io.json_utils import read_document
            from ..experiments.temporal_reporting import temporal_columns
            protocol = read_document(protocol_file)["protocol"]
            self.mlflow.log_params({f"protocol/{k}": v for k, v in protocol.items()
                                    if isinstance(v, (str, int, float, bool))})
            for key, value in temporal_columns(output).items():
                if type(value) in (int, float):
                    self.mlflow.log_metric(f"protocol/{key}", value)
        for path in output.iterdir():
            if path.is_file() and path.suffix in (".json", ".yaml", ".csv"):
                self.mlflow.log_artifact(str(path))
        # Aucun TIFF, checkpoint, token ou masque de support téléversé automatiquement.

    def __exit__(self, exc_type, *_):
        if self.mlflow is not None:
            self.mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
