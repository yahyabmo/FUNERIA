"""Exécution séquentielle d'une liste de configurations indépendantes."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import re
import traceback
from uuid import uuid4
import yaml
from ..io.json_utils import write_json
from .config import absolute
from .preparation import prepare_case
from .execution import run_inference
from .reporting import summary_row, write_summary


def _safe_name(name: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    if not result:
        raise ValueError("Nom de sortie sans caractères utilisables.")
    return result[:80]


def run_campaign(variants: list[tuple[str, dict]], cwd: Path, directory: Path | None = None) -> Path:
    if not variants:
        raise ValueError("Campagne vide.")
    cfg0 = variants[0][1]
    if any(cfg["output"] != cfg0["output"] for _, cfg in variants):
        raise ValueError("Les runs d'une campagne doivent partager le réglage output.")
    report = cfg0.get("report", {"enabled": False})
    if any(cfg.get("report", {"enabled": False}) != report for _, cfg in variants):
        raise ValueError("Les runs d'une campagne doivent partager le reglage report.")
    render = report["enabled"] and any(cfg["action"] == "run" for _, cfg in variants)
    if render:
        from ..reports.plots import figure
        figure().clear()
    if directory is None:
        root = absolute(cfg0["output"]["root"], cwd)
        custom = cfg0["output"]["name"]
        name = _safe_name(custom) if custom else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid4().hex[:6]
        if not custom and cfg0.get("workflow", "guided") != "guided":
            name = f"{cfg0['workflow']}_{name}"
        directory = root / name
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)  # Hydra a déjà créé son dossier.
    lock = directory / ".campaign.lock"
    if (directory / "campaign_status.json").exists():
        raise FileExistsError(f"Campagne déjà présente : {directory}")
    with lock.open("x"):
        pass
    rows, cache = [], {}
    try:
        write_json(directory / "campaign_status.json", {"status": "running", "planned": len(variants)})
        (directory / "campaign.yaml").write_text(yaml.safe_dump(
            [{"name": name, "configuration": cfg} for name, cfg in variants], sort_keys=False), encoding="utf-8")
        print(f"Campagne : {directory}\n{len(variants)} expérience(s), exécution séquentielle.", flush=True)
        for index, (name, cfg) in enumerate(variants):
            child = directory / f"{index:03d}_{_safe_name(name)}"
            print(f"\n[{index+1}/{len(variants)}] {name}", flush=True)
            error = None
            try:
                prepare_case(cfg, cwd, child, cache)
                status = {"plan": "planned", "prepare": "prepared", "run": "completed"}[cfg["action"]]
                if cfg["action"] == "run":
                    run_inference(child, cwd)
            except BaseException as exc:
                child.mkdir(parents=True, exist_ok=True)
                status, error = "failed", f"{type(exc).__name__}: {exc}"
                (child / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"  ÉCHEC : {error}", flush=True)
                if not isinstance(exc, Exception) or not cfg["continue_on_error"]:
                    write_json(child / "experiment_status.json", {"status": status, "error": error})
                    rows.append(summary_row(child, name, status, error))
                    write_summary(directory, rows)
                    raise
            write_json(child / "experiment_status.json", {"status": status, "error": error})
            rows.append(summary_row(child, name, status, error))
            write_summary(directory, rows)
        final_status = "completed_with_errors" if any(r["status"] == "failed" for r in rows) else "completed"
        write_json(directory / "campaign_status.json", {"status": final_status, "finished": len(rows)})
    except BaseException:
        write_json(directory / "campaign_status.json", {"status": "failed", "finished": len(rows)})
        raise
    finally:
        lock.unlink(missing_ok=True)
    if render:
        from ..reports.build import build_report
        path = build_report(directory, directory / "report", slices=report["slices"],
                            interactive=report["interactive"])
        print(f"Rapport HTML : {path}", flush=True)
    return directory
