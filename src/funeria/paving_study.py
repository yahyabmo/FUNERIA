"""Offline, data-grounded comparison of spatial tilings; no SAM inference."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from .cubes.geometry import _starts
from .geometry import Crop
from .io.json_utils import read_document, write_json
from .io.tiff import TiffVolume
from .preprocessing import fit_window
from .rapid_discovery import plan
from .reports.data import load_result
from .reports.html import cards, image_gallery, link, note, table, text, write_page
from .reports.plots import figure, save
from .reports.paving_context import coverage_note, introduction


def axis_intervals(bounds, size, overlap, tail=False):
    if type(size) is not int or type(overlap) is not int or not 0 < overlap < size:
        raise ValueError("Taille et recouvrement entiers avec 0 < overlap < size requis.")
    low, high = bounds
    starts = (_starts(bounds, size, overlap) if not tail or high - low <= size
              else list(range(low, high - overlap, size - overlap)))
    return [(start, min(start + size, high)) for start in starts]


def grid(region, size, overlap, tail=False):
    sizes = (size,)*3 if type(size) is int else tuple(size)
    overlaps = (overlap,)*3 if type(overlap) is int else tuple(overlap)
    if len(sizes) != 3 or len(overlaps) != 3:
        raise ValueError("Trois tailles et recouvrements ZYX requis.")
    return [Crop(*bounds) for bounds in product(
        *(axis_intervals(getattr(region, a), s, o, tail) for a, s, o in zip("zyx", sizes, overlaps)))]


def summarize(name, region, tiles, initial, supported, tradeoff):
    covered = np.zeros(region.shape, bool)
    for tile in tiles:
        slices = tuple(slice(getattr(tile, a)[0] - getattr(region, a)[0],
                             getattr(tile, a)[1] - getattr(region, a)[0]) for a in "zyx")
        covered[slices] = True
    volume = int(np.prod(region.shape))
    return {"name": name, "exploration_tiles": len(tiles), "initial_visits": len(initial),
            "total_visits": len(tiles) + len(initial), "coverage_percent": 100 * covered.mean(),
            "voxel_passes_per_source_voxel": sum(int(np.prod(c.shape)) for c in tiles + initial) / volume,
            "supported": supported, "tradeoff": tradeoff}


def layouts(region, foreground):
    rows = []
    for name, size, overlap, tail, supported, tradeoff in (
        ("64 / recouvrement 16", 64, 16, False, "Cubes existants",
         "Petits champs : nombreux redemarrages, nombreuses frontieres et moins de contexte."),
        ("128 / recouvrement 32", 128, 32, False, "Cubes existants",
         "Reference dense : davantage de preuves de raccordement, mais redondance importante."),
        ("128 / recouvrement 16", 128, 16, False, "Cubes existants",
         "Moins de visites ; moins de recouvrement pour raccorder les IDs. Qualite non mesuree."),
        ("Paves 32Z x 128XY", (32, 128, 128), (8, 32, 32), False, "Tailles anisotropes existantes",
         "Trajets Z plus courts, mais davantage de raccordements ; les propagations X/Y restent longues."),
        ("256 / recouvrement 64", 256, 64, False, "Theorique : limite actuelle 128",
         "Moins de cubes, mais plus de candidats et de coupes par candidat. Le dernier etage recouvre presque le premier."),
        ("128 / bords tronques", 128, 32, True, "Theorique : parcours a implementer",
         "Evite de reculer le dernier cube ; moins de voxels revisites, mais champs et echelles variables aux bords.")):
        tiles = grid(region, size, overlap, tail)
        initial = [tile for tile in tiles if tile.z[0] == region.z[0]]
        rows.append((summarize(name, region, tiles, initial, supported, tradeoff), tiles))
    tiles = grid(region, 128, 32)
    def occupied(tile, first=False):
        z = slice(0, 1) if first else slice(tile.z[0] - region.z[0], tile.z[1] - region.z[0])
        return bool(foreground[z, tile.y[0]-region.y[0]:tile.y[1]-region.y[0],
                               tile.x[0]-region.x[0]:tile.x[1]-region.x[0]].any())
    active = [tile for tile in tiles if occupied(tile)]
    initial = [tile for tile in tiles if tile.z[0] == region.z[0] and occupied(tile, True)]
    rows.append((summarize("128 / fond exclu", region, active, initial, "Theorique : filtrage a implementer",
                          "Ecarte uniquement les tuiles sans intensite > seuil. Ce seuil ne distingue pas os, paroi et sediment."),
                 active))
    y0, x0 = region.y[0] + round(region.shape[1] * .325), region.x[0] + round(region.shape[2] * .7)
    column = Crop(region.z, (y0, min(y0+128, region.y[1])), (x0, min(x0+128, region.x[1])))
    tiles = grid(column, 128, 32)
    rows.append((summarize("Colonne 128 x 128", region, tiles, [tiles[0]], "Crop existant",
                          "Contexte local seulement : la couverture manquante ne signifie pas absence d'os."), tiles))
    return rows


def render_layout(path, background, region, tiles, title):
    from matplotlib.patches import Rectangle
    fig = figure(5, 5)
    ax = fig.subplots()
    ax.imshow(background, extent=(region.x[0], region.x[1], region.y[1], region.y[0]))
    bounds = sorted({(tile.y, tile.x) for tile in tiles})
    for y, x in bounds:
        ax.add_patch(Rectangle((x[0], y[0]), x[1]-x[0], y[1]-y[0],
                               linewidth=.7, edgecolor="#00e3eb", facecolor="none"))
    ax.set(title=title, xlabel="X (pixels source)", ylabel="Y (pixels source)")
    save(fig, path)


def run(config, output: Path, demo: Path | None = None, calibration: Path | None = None):
    episode, region, schedule = plan(config)
    result = load_result(demo.resolve(), demo.name) if demo else None
    if result and result.status != "completed":
        raise ValueError("La demonstration liee doit etre un run termine.")
    if result and (Crop.from_dict(result.meta["crop_bounds"]) != region
                   or tuple(result.meta["source_shape_zyx"]) != episode.image.shape_zyx):
        raise ValueError("La demonstration et l'etude doivent partager la region et la grille source.")
    measured = load_result(calibration.resolve(), calibration.name) if calibration else None
    if measured and (measured.status != "completed" or measured.meta["volume_id"] != episode.volume_id):
        raise ValueError("Calibration terminee sur le meme volume requise.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with TiffVolume(episode.image) as reader:
        window, _ = fit_window(reader, region, config["preprocessing"])
        foreground = np.stack([reader.plane(z, region) > config["discovery"]["foreground_threshold"]
                               for z in range(*region.z)])
        shown_z = (region.z[0] + region.z[1]) // 2
        background = window.rgb(reader.plane(shown_z, region))
    plans = layouts(region, foreground)
    write_json(output / "paving_statistics.json", {
        "crop": region.metadata(), "foreground_threshold": config["discovery"]["foreground_threshold"],
        "foreground_voxel_percent": float(100 * foreground.mean()),
        "plans": [row for row, _ in plans]})
    body = introduction(result, schedule, region, output)
    body += "</section><section><h2>Formalisation du pavage</h2>"
    body += "<p>Pour chaque axe de longueur L, cote s et recouvrement o : pas = s - o ; " \
            "n = 1 si L &le; s, sinon n = ceil((L - s)/(s - o)) + 1. " \
            "Le parcours actuel recule le dernier cube pour le garder entier : son recouvrement peut depasser o.</p>" \
            "<p>N = nZ &times; nY &times; nX cubes spatiaux. Avec initialisation de toute la premiere couche : " \
            "Nvisites = N + nY &times; nX, car le premier etage est revisite pour decouvrir les objets apparus apres Z0.</p>" \
            "<p>La redondance ci-dessous est la somme des volumes visites, initialisation incluse, divisee par le volume " \
            "de la region. Ce n'est <b>pas</b> un facteur de temps GPU : SAM2 redimensionne chaque plan en interne.</p>"
    body += table(["Pavage", "Cubes spatiaux", "Visites init.", "Total", "Couverture volume (%)",
                   "Passages voxel / voxel source", "Disponibilite"],
                  [[text(row[k]) if k not in ("coverage_percent", "voxel_passes_per_source_voxel")
                    else f"{row[k]:.2f}" for k in ("name", "exploration_tiles", "initial_visits", "total_visits",
                                                 "coverage_percent", "voxel_passes_per_source_voxel", "supported")]
                   for row, _ in plans])
    body += "</section><section><h2>Pavages dans le contexte de l'urne</h2>"
    body += note(f"Projection XY des tuiles sur l'image Z={shown_z}, pas une prediction d'os. "
                 "Les plans theoriques n'ont pas ete executes par SAM2.")
    body += '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px">'
    for index, (row, tiles) in enumerate(plans):
        filename = f"pavage_{index}.png"
        render_layout(output / filename, background, region, tiles, row["name"])
        body += "<div>" + image_gallery([(filename, row["name"])]) + note(row["tradeoff"]) + "</div>"
    body += "</div></section><section><h2>Pourquoi davantage de VRAM ne suffit pas</h2>"
    body += "<p>Le cout du moteur cubes depend surtout du nombre de candidats, d'ancrages et d'axes : " \
            "T &asymp; somme(decouverte des plans) + somme(candidats &times; propagations par axe). " \
            "Le temps d'un candidat ne permet pas de deduire le temps d'un cube entier.</p>" \
            "<p>Le mode rapide partage l'encodage de chaque image entre les objets dans une seule session. " \
            "Le gain global vient aussi de la suppression du vote XYZ " \
            "et des plafonds : ce n'est pas une acceleration a resultats identiques du moteur cubes.</p>" \
            "<p>Un plus grand cube peut ameliorer le contexte et reduire les frontieres, mais augmente les candidats " \
            "et la longueur des propagations. A resolution interne fixe, les petits fragments occupent aussi " \
            "moins de pixels. Ces effets sur la qualite doivent etre mesures, pas supposes.</p>"
    if measured:
        profile = read_document(measured.root / "encoder_profile.json")
        body += cards([("Calibration : coupes", measured.meta["shape_zyx"][0]),
                       ("IDs calibres", len(measured.meta["object_ids"])),
                       ("Appels encodeur image", profile["image_encoder_calls"]),
                       ("Duree calibree (s)", measured.resources["wall_seconds"])])
        import os
        body += link("Voir la calibration automatique et ses limites",
                     os.path.relpath(measured.root / "rapport_html/index.html", output))
    body += note("GPU actif a 100 % ne signifie pas occupation optimale de toutes ses unites ; "
                 "VRAM libre ne signifie pas GPU inactif. Ne pas activer une autre precision ou supprimer "
                 "l'offload sans mesurer les differences de masques et la memoire maximale.")
    body += "</section><section><h2>Faut-il couvrir toute la couche ?</h2>"
    body += "<ul><li>Oui pour revendiquer un examen spatial complet de cette couche, mais pas necessairement avec " \
            "un pavage : la demonstration traite la coupe XY entiere en une fois.</li>" \
            "<li>Non pour une etude locale : une colonne coute moins, mais son resultat ne generalise pas au reste.</li>" \
            "<li>Le fond peut etre ecarte par un critere explicite compatible avec le seuil. Cela ne remplace pas " \
            "un detecteur d'os et ne garantit pas un gain majeur dans une urne dense.</li>" \
            "<li>Un pavage adaptatif autour des objets connus economise du travail, mais manque les nouveaux objets " \
            "hors de ces zones sans un balayage de decouverte independant.</li></ul>"
    body += coverage_note(result, schedule, region)
    write_page(output / "index.html", "Urne : demonstration et choix du pavage", body + "</section>")
    return output / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    print(run(read_document(args.config), args.output, args.demo, args.calibration))


if __name__ == "__main__":
    main()
