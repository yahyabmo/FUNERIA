"""Générer un dossier HTML autonome, sans écraser les résultats ni servir de données en ligne."""
from datetime import datetime, timezone
from pathlib import Path
from ..io.json_utils import write_json
from .data import collect, optional_json, preview_indices, resolve_source
from .html import link, write_page
from .pages import campaign_page, detail_page
from .plots import campaign_plot, figure, run_plots
from .previews import create_previews, napari_command


def build_report(source: Path, output: Path | None = None, *, latest: bool = False,
                 slices: int = 3, metrics_only: bool = False, interactive: bool = False) -> Path:
    if type(slices) is not int or not 1 <= slices <= 12:
        raise ValueError("--slices doit être compris entre 1 et 12.")
    if interactive and metrics_only:
        raise ValueError("--interactive et --metrics-only sont incompatibles.")
    source = resolve_source(source, latest)
    results, status = collect(source)
    # Vérifier la dépendance optionnelle avant de créer le dossier de rapport.
    figure().clear()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = output.resolve() if output else source / f"report_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report_status.json", {"status": "running", "source": str(source)})
    groups = {key: f"G{i+1}" for i, key in enumerate(dict.fromkeys(r.group for r in results if r.group))}
    campaign = (source / "campaign_status.json").is_file()
    try:
        for i, result in enumerate(results):
            folder = output / f"run_{i:03d}" if campaign else output
            if campaign:
                folder.mkdir()
            if result.status == "completed" and result.meta.get("mode") == "automatic_independent_slices":
                if interactive:
                    raise ValueError("Le mode automatique par coupe n'a pas d'IDs : retirer --interactive.")
                from .rapid import independent_page
                body = independent_page(result, folder, slices, metrics_only)
                if campaign:
                    body = f'<p>{link("Retour a la campagne", "../index.html")}</p>' + body
                write_page(folder / "index.html", result.name, body)
                continue
            if result.status == "completed" and result.meta.get("mode") == "automatic_z_tracking":
                from .rapid import rapid_page
                body = rapid_page(result, folder, slices, metrics_only)
                if campaign:
                    body = f'<p>{link("Retour a la campagne", "../index.html")}</p>' + body
                write_page(folder / "index.html", result.name, body)
                continue
            if result.status == "completed" and result.meta.get("mode") == "experimental_cube_memory":
                from .cubes import cube_page
                body = cube_page(result, folder, slices, metrics_only)
                if campaign:
                    body = f'<p>{link("Retour a la campagne", "../index.html")}</p>' + body
                write_page(folder / "index.html", result.name, body)
                continue
            charts, previews, command = [], [], None
            if result.status == "completed":
                charts = run_plots(result, folder)
                indices = preview_indices(result, slices)
                if not metrics_only:
                    previews = create_previews(result, folder, indices)
                    command = napari_command(result, indices[0])
            body = detail_page(result, charts, previews, command, metrics_only)
            if interactive and result.status == "completed":
                from .interactive import interactive_section
                body = interactive_section(result, folder) + body
            if campaign:
                body = f'<p>{link("← Retour à la campagne", "../index.html")}</p>' + body
            write_page(folder / "index.html", result.name, body)
        if campaign:
            chart = campaign_plot(results, groups, output / "campaign.png")
            body = campaign_page(source, status, results, groups, chart, optional_json(source, "aggregates.json"))
            write_page(output / "index.html", "Vue d'ensemble de la campagne", body)
        write_json(output / "report_status.json", {"status": "completed", "source": str(source),
                                                  "runs": len(results), "metrics_only": metrics_only})
    except BaseException as exc:
        write_json(output / "report_status.json", {"status": "failed", "exception": type(exc).__name__,
                                                  "message": str(exc), "source": str(source)})
        raise
    return output / "index.html"
