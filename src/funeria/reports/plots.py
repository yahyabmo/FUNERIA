"""Figures statiques, sans Qt ni serveur graphique."""
from pathlib import Path
import numpy as np
from .data import Result, number, read_csv


def figure(width=10, height=4):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as exc:
        raise RuntimeError('Installer les graphiques : python -m pip install -e ".[plots]"') from exc
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def save(fig, path: Path):
    fig.savefig(path, dpi=130)
    fig.clear()


def run_plots(result: Result, folder: Path) -> list[tuple[str, str]]:
    generated = []
    union = sorted((r for r in result.slices if r["target"] == "union"), key=lambda r: int(r["z"]))
    if union:
        fig = figure(10, 6)
        score, area = fig.subplots(2, 1, sharex=True)
        zs = [int(r["z"]) for r in union]
        for key, color in (("dice", "#176cba"), ("iou", "#8145a5")):
            values = [number(r.get(key)) for r in union]
            score.plot(zs, [np.nan if v is None else v for v in values], label=key.upper(), color=color)
        for z in result.meta["support_z"]:
            score.axvline(z, color="#df9b00", alpha=.4, linewidth=2)
        primary = [r for r in union if result.is_primary(r) and number(r.get("dice")) is not None]
        score.scatter([int(r["z"]) for r in primary], [float(r["dice"]) for r in primary],
                      s=24, color="#176cba", label=f"Coupes {result.primary}")
        score.set(ylabel="Score (1 = meilleur)", ylim=(-.04, 1.04),
                  title="Union : Dice / IoU par coupe ; lignes jaunes = supports")
        score.legend(loc="lower right")
        for name, keys, color in (("Prédiction valide", ("tp", "fp"), "#176cba"),
                                  ("Référence valide", ("tp", "fn"), "#b84335")):
            area.plot(zs, [sum(int(r[k]) for k in keys) for r in union], label=name, color=color)
        area.set(xlabel="Z global (TIFF source)", ylabel="Aire (pixels)", title="Aires dans la zone évaluée")
        area.legend()
        save(fig, folder / "scores.png")
        generated.append(("scores.png", "Scores et aires par coupe"))
    geometry = read_csv(result.root, "geometry_slices.csv")
    if geometry:
        fig = figure(10, 5)
        area, displacement = fig.subplots(2, 1, sharex=True)
        ids = sorted({int(r["object_id"]) for r in geometry})
        # Les CSV détaillés conservent tous les objets ; limiter seulement la légende du graphique.
        for oid in ids[:12]:
            rows = sorted((r for r in geometry if int(r["object_id"]) == oid), key=lambda r: int(r["z"]))
            zs = [int(r["z"]) for r in rows]
            area.plot(zs, [float(r["area"]) for r in rows], label=str(oid))
            displacement.plot(zs, [number(r["centroid_displacement_pixels"])
                                   if r["centroid_displacement_pixels"] else np.nan for r in rows])
        area.set(ylabel="Aire prédite", title=f"Diagnostics sans GT (objets affichés : {min(12, len(ids))}/{len(ids)})")
        area.legend(title="ID", ncols=6, fontsize=8)
        displacement.set(xlabel="Z global", ylabel="Déplacement XY (pixels)")
        save(fig, folder / "geometry.png")
        generated.append(("geometry.png", "Géométrie des prédictions — pas une mesure de justesse"))
    return generated


def campaign_plot(results: list[Result], groups: dict, path: Path) -> bool:
    rows = [r for r in results if r.status == "completed" and r.scores.get("dice") is not None]
    if not rows:
        return False
    fig = figure(11, max(3, len(rows)*.38+1))
    ax = fig.subplots()
    labels = [f"{r.name} [{groups.get(r.group, 'non groupé')}; {r.primary}]" for r in rows]
    values = [r.scores["dice"] for r in rows]
    ax.barh(range(len(rows)), values, color="#176cba")
    ax.set_yticks(range(len(rows)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.14), xlabel="Dice volumique du sous-ensemble primaire",
           title="Aperçu descriptif — pas de classement entre protocoles différents")
    for i, v in enumerate(values):
        ax.text(v+.01, i, f"{v:.3f}", va="center", fontsize=9)
    save(fig, path)
    return True
