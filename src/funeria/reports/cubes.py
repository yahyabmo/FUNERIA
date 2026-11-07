"""Cube-discovery HTML: initial detections, reobservations and new provisional IDs."""
from collections import Counter
import json
from pathlib import Path
from ..io.json_utils import read_document
from .cube_previews import cube_previews
from .data import Result, preview_indices
from .html import cards, fmt, image_gallery, note, table, text
from .plots import figure, save
from .previews import napari_command


def cube_page(result: Result, folder: Path, slices: int, metrics_only: bool) -> str:
    registry = read_document(result.root / "predictions/objects.json")
    config = read_document(result.root / "config_resolved.yaml")
    with (result.root / "predictions/observations.jsonl").open(encoding="utf-8") as handle:
        events = [json.loads(line) for line in handle if line.strip()]
    objects = registry["objects"]
    ids = [row["object_id"] for row in objects]
    cubes = registry["completed_cubes"]
    bounds = {cube["index"]: cube["crop"] for cube in cubes}
    new = {event["object_id"]: event for event in events if event["decision"] == "new"}
    if (len(set(ids)) != len(ids) or set(ids) != set(result.meta["object_ids"])
            or set(new) != set(ids) or len(new) != sum(e["decision"] == "new" for e in events)
            or Counter(e["decision"] for e in events) != Counter(registry["decisions"])
            or registry["decisions"] != result.meta["decisions"]
            or len(bounds) != len(cubes) or any(e["cube"] not in bounds for e in events)
            or any(e["object_id"] not in new for e in events if e["decision"] == "matched")):
        raise ValueError("Cube report: inconsistent registry or observation log.")
    if not cubes:
        raise ValueError("Cube report: no completed cube.")
    first_cube = min(bounds)
    initialization = config.get("cubes", {}).get("initialization", "all_anchors")
    oracle = bool(result.meta.get("oracle_initialization"))
    initial_ids = {oid for oid, event in new.items()
                   if (event["source"]["kind"] == "gt_mask" if oracle else
                       event["source"]["phase"] == "initialization" if initialization == "first_z_layer"
                       else event["cube"] == first_cube)}
    tracked_ids = {row["object_id"] for row in objects
                   if len({tuple(tuple(bounds[i][axis]) for axis in "zyx") for i in row["cubes"]}) > 1}
    rejected = sum(e["decision"] not in ("new", "matched") for e in events)
    first_z = result.meta["crop_bounds"]["z"][0]
    previews = [] if metrics_only else cube_previews(result, folder, preview_indices(result, slices), initial_ids)
    video = result.backend.get("video", result.backend)
    body = "<section><h2>Decouverte automatique par cubes</h2>"
    body += f'<p class="path">{text(result.root)}</p>'
    context_note = ("EXPERIMENTAL - identifiants geometriques provisoires, pas des os anatomiques valides. " +
                    ("ORACLE : initialisation par masques GT sur un seul plan ; "
                     "les decouvertes suivantes n'utilisent pas la GT." if oracle else
                     "Aucune annotation ni prompt GT n'est utilise pour la decouverte."))
    body += note(context_note, True)
    body += table(["Backend", "Region ZYX", "Initialisation", "Premiere coupe Z"],
                  [[text(video.get("name")), text(result.meta["crop_bounds"]),
                    text(initialization), fmt(first_z)]])
    if oracle:
        body += note(f"Support GT sur Z={config['initial_masks']['z']}, "
                     f"labels={config['initial_masks']['labels']}. Masques exacts conserves sur le support ; "
                     "propagation avant/arriere non causale. Aucun score de qualite hors support n'est valide.")
    elif initialization == "first_z_layer":
        body += note(f"Initialisation sur toute la couche Z={first_z}, tuile par tuile, avant toute "
                     "decouverte profonde. Ensuite exploration multi-axe, y compris revisite du premier "
                     "etage pour decouvrir les objets absents de la coupe initiale. "
                     "Ce parcours avant/arriere n'est pas strictement causal.")
    elif initialization == "first_z":
        body += note(f"Premier cube : propositions sur Z={first_z} uniquement, puis suivi multi-axe. "
                     "Cubes suivants : reprise des objets connus et recherche de nouveaux objets. "
                     "Les propagations avant/arriere peuvent affiner les premieres coupes : ce n'est pas un flux causal.")
    else:
        body += note("Le premier cube utilise plusieurs ancrages : ses objets ne sont pas tous "
                     "des detections de la premiere coupe Z.")
    period = config.get("cubes", {}).get("discovery_period")
    if period is not None:
        body += note(f"Decouverte Z uniquement tous les {period} plans depuis "
                     f"Z={config['cubes']['discovery_origin_z']}, hors support ; "
                     "les plans peuvent etre revisites dans les cubes chevauchants. Vote multi-axe conserve.")
    body += cards([("Visites de cubes terminees", len(cubes)),
                   ("IDs de la couche initiale" if initialization == "first_z_layer"
                    else "IDs du premier cube", len(initial_ids)),
                   ("IDs initiaux reobserves", len(initial_ids & tracked_ids)),
                   ("Nouveaux IDs pendant l'exploration" if initialization == "first_z_layer"
                    else "Nouveaux IDs dans les cubes suivants", len(ids) - len(initial_ids)),
                   ("Nouveaux IDs reobserves", len(tracked_ids - initial_ids)),
                   ("Observations ecartees", rejected),
                   ("Temps mural (s)", result.resources.get("wall_seconds"))])
    performance_path = result.root / "performance.json"
    if performance_path.exists():
        performance = read_document(performance_path)
        body += cards([("Coupes-objets propagees/s", performance["propagated_frames_per_second"]),
                       ("Plans de decouverte visites", performance["totals"]["discovery_planes"]),
                       ("Appels de suivi SAM2", performance["totals"]["tracking_calls"]),
                       ("Candidats propages", performance["totals"]["candidates"])])
        body += note("Debit mesure dans les cubes, decouverte comprise ; hors chargement du modele et HTML. "
                     "Les coupes-objets peuvent etre revisitees : ce n'est pas un debit de cubes/s "
                     "ni un score de precision.")
    if not initial_ids:
        where = "sur la couche initiale" if initialization == "first_z_layer" else "dans le premier cube"
        body += note(f"Aucune detection retenue {where} : le suivi des objets initiaux "
                     "n'est pas mesurable pour ce run. Ce resultat ne prouve pas l'absence d'os.", True)
    body += note("Nouveau ID ne prouve pas nouvel os : une fragmentation peut creer plusieurs IDs. "
                 "Une reobservation dans plusieurs cubes ne prouve pas une identite anatomique correcte.", True)
    if not metrics_only:
        body += '</section><section><h2>Visualisation interactive</h2>' \
                '<p><a href="viewer.html" target="_blank">Ouvrir le visualiseur en grand</a> : ' \
                'toutes les coupes, lecture animee, opacite et distinction initiaux / nouveaux.</p>' \
                '<iframe src="viewer.html" title="Exploration interactive de l\'urne" ' \
                'style="width:100%;height:900px;border:0"></iframe>'
    body += "</section><section><h2>Progression entre cubes</h2>"
    rows, totals, new_counts, matched_counts = [], [], [], []
    total = 0
    for cube in cubes:
        index = cube["index"]
        observations = [event for event in events if event["cube"] == index]
        discovered = {e["object_id"] for e in observations if e["decision"] == "new"}
        matched = {e["object_id"] for e in observations if e["decision"] == "matched"}
        discarded = sum(e["decision"] not in ("new", "matched") for e in observations)
        total += len(discovered)
        totals.append(total)
        new_counts.append(len(discovered))
        matched_counts.append(len(matched))
        rows.append([fmt(index + 1), text(cube["crop"]), text(sorted(discovered)),
                     text(sorted(matched)), fmt(discarded)])
    body += table(["Cube (1-based)", "Bornes globales", "Nouveaux IDs",
                   "IDs reobserves", "Observations ecartees"], rows)
    fig = figure(10, 4)
    ax = fig.subplots()
    xs = [cube["index"] + 1 for cube in cubes]
    ax.plot(xs, totals, "o-", label="IDs cumules")
    ax.plot(xs, new_counts, "o-", label="Nouveaux IDs")
    ax.plot(xs, matched_counts, "o-", label="IDs reobserves")
    ax.set(xlabel="Visite de cube (1-based)", ylabel="Nombre d'IDs provisoires")
    if len(xs) <= 12:
        ax.set_xticks(xs)
    ax.legend()
    save(fig, folder / "cube_progress.png")
    body += image_gallery([("cube_progress.png", "Decouverte et reobservation, pas un score de qualite")])
    body += "</section><section><h2>Registre des objets provisoires</h2>"
    rows = []
    for obj in objects:
        event = new[obj["object_id"]]
        source = event["source"]
        axis = source["axis"]
        if axis not in ("z", "y", "x"):
            raise ValueError("Cube report: invalid discovery axis.")
        origin = bounds[event["cube"]][axis][0] + source["anchor_local"]
        rows.append([fmt(obj["object_id"]), fmt(event["cube"] + 1), text(f"{axis.upper()}={origin}"),
                     text(obj["bbox_zyx"]), text([i + 1 for i in obj["cubes"]]), fmt(obj["voxels"])])
    body += table(["ID", "Cube de decouverte", "Plan de decouverte", "Boite globale ZYX",
                   "Cubes ayant observe l'ID", "Voxels finaux"], rows)
    body += "</section><section><h2>Premiere coupe et suivi dans les autres couches</h2>"
    if metrics_only:
        body += note("Mode --metrics-only : TIFF et masques non ouverts.")
    else:
        body += image_gallery(previews)
        body += note("Image, union orange et IDs colores sur la meme grille native. "
                     "Couleurs stables entre coupes, repetees apres 20 IDs. "
                     "La premiere coupe est incluse ; les autres apercus sont repartis dans la region exploree.")
        body += "<details><summary>Inspecter toutes les coupes et les instances dans Napari</summary>" \
                f"<pre>{text(napari_command(result, first_z))}</pre></details>"
    body += "</section><section><h2>Limites d'interpretation</h2>"
    body += note("Pas de score de qualite valide pour les cubes : aucun Dice, rappel anatomique ou "
                 "taux de decouverte correcte n'est invente. Les comptes sont des diagnostics du registre. "
                 "Les vrais/faux raccordements et les os manques restent a verifier sur une reference.", True)
    return body + "</section>"
