"""Presentation of budgeted automatic discovery, without anatomical quality claims."""
import json
import numpy as np
from .cube_previews import cube_previews
from .data import preview_indices
from .html import cards, image_gallery, note, table, text
from ..io.json_utils import read_document
from ..io.tiff import TiffVolume
from .previews import preview_source
from .plots import figure, save


def rapid_page(result, folder, slices, metrics_only):
    meta = result.meta
    objects = read_document(result.root / "objects.json")["objects"]
    events = [json.loads(line) for line in (result.root / "discovery.jsonl").read_text().splitlines()]
    ids = [obj["object_id"] for obj in objects]
    schedule = meta["discovery_schedule"]
    births = {str(obj["object_id"]): obj["birth_z"] for obj in objects}
    if (len(set(ids)) != len(ids) or set(ids) != set(meta["object_ids"]) or births != meta["birth_z"]
            or [event["z"] for event in events] != schedule["anchors"]
            or sum(event["selected"] for event in events) != len(ids)):
        raise ValueError("Registre ou calendrier de decouverte incoherent.")
    initial = {int(oid) for oid, z in births.items() if z == meta["crop_bounds"]["z"][0]}
    previews = [] if metrics_only else cube_previews(result, folder, preview_indices(result, slices), initial)
    body = "<section><h2>Decouverte automatique et suivi Z - demonstration bornee</h2>"
    body += note("NOUVEAU PROTOCOLE : grandes coupes XY, une session video partagee, Z uniquement. "
                 "Pas de pavage XYZ, pas de vote entre axes, aucune annotation ni prompt GT. "
                 "Les objets sont des propositions SAM2, pas des os anatomiques valides.", True)
    body += cards([("Coupes completes", meta["shape_zyx"][0]), ("IDs initiaux", len(initial)),
                   ("IDs decouverts ensuite", len(ids) - len(initial)),
                   ("Propositions omises par le budget", sum(e["budget_omitted"] for e in events)),
                   ("Temps mural (s)", result.resources.get("wall_seconds"))])
    body += table(["Region ZYX", "Plans de decouverte", "Maximum par plan", "Maximum total"],
                  [[text(meta["crop_bounds"]), text(schedule["anchors"]),
                    text(schedule["max_new_per_anchor"]), text(schedule["max_objects"])]])
    body += note("Une absence avant l'initialisation d'un ID n'est pas une absence anatomique. "
                 "Entre les plans de decouverte, seuls les objets deja initialises sont suivis. "
                 "Le classement par score SAM et les plafonds peuvent ecarter de vrais os.", True)
    if not initial:
        body += note("Aucun ID initial retenu : le suivi depuis la premiere couche n'est pas demonstrable.", True)
    body += "</section><section><h2>Parcourir toute la region</h2>"
    if metrics_only:
        body += note("Mode --metrics-only : TIFF et masques non ouverts.")
    else:
        body += '<p><a href="viewer.html" target="_blank">Ouvrir le visualiseur en grand</a></p>' \
                '<iframe src="viewer.html" title="Exploration Z de l\'urne" ' \
                'style="width:100%;height:900px;border:0"></iframe>'
    body += "</section><section><h2>Decisions de decouverte</h2>"
    body += table(["Z", "Propositions", "Recouvrement connu rejete", "Doublons supprimes",
                   "Distinctes", "Initialisees", "Omissions budget", "IDs actifs"],
                  [[text(e[key]) for key in ("z", "offered", "known_overlap_rejected", "deduplicated",
                                            "distinct", "selected", "budget_omitted", "active_objects")]
                   for e in events])
    body += "</section><section><h2>Registre des identifiants provisoires</h2>"
    body += table(["ID", "Couche de naissance", "Score SAM du support (pas une precision)", "Pixels du support"],
                  [[text(obj[key]) for key in ("object_id", "birth_z", "score", "seed_pixels")]
                   for obj in objects])
    body += "</section><section><h2>Apercus statiques et presence des predictions</h2>"
    body += image_gallery(previews)
    body += note("Pas de Dice ni de taux de decouverte correcte : la qualite anatomique reste a verifier. "
                 "Les couleurs d'ID se repetent apres 20 ; les numeros visibles distinguent les identifiants.", True)
    return body + "</section>"


def independent_page(result, folder, slices, metrics_only):
    body = "<section><h2>Decouverte automatique par coupe</h2>"
    body += note("Union binaire de propositions independantes : aucun suivi d'identites 3D, "
                 "aucun prompt GT et aucune qualite anatomique validee.", True)
    body += cards([("Coupes", result.meta["shape_zyx"][0]),
                   ("Temps mural (s)", result.resources.get("wall_seconds"))])
    body += table(["Region ZYX", "Evaluation"], [[text(result.meta["crop_bounds"]), "Non evaluee"]])
    if metrics_only:
        return body + note("Mode --metrics-only : pixels non ouverts.") + "</section>"
    _, _, crop, spec, transform = preview_source(result)
    union = np.load(result.root / "predictions/union.npy", mmap_mode="r", allow_pickle=False)
    previews = []
    try:
        if union.shape != crop.shape:
            raise ValueError("Forme de l'union automatique incompatible avec les metadonnees.")
        with TiffVolume(spec) as reader:
            for z in preview_indices(result, slices):
                prediction = union[crop.local_z(z)]
                if not np.isin(prediction, [0, 1]).all():
                    raise ValueError("Union automatique non binaire.")
                background = transform.rgb(reader.plane(z, crop))
                fig = figure(10, 5)
                axes = fig.subplots(1, 2)
                for ax in axes:
                    ax.imshow(background, interpolation="nearest")
                    ax.set_axis_off()
                overlay = np.zeros((*prediction.shape, 4))
                overlay[prediction.astype(bool)] = (1., .65, 0., .65)
                axes[0].set_title(f"Image - Z={z}")
                axes[1].imshow(overlay, interpolation="nearest")
                axes[1].set_title("Union predite, sans identites")
                filename = f"slice_z{z}.png"
                save(fig, folder / filename)
                previews.append((filename, f"Z={z} - propositions non validees"))
    finally:
        union._mmap.close()
    return body + image_gallery(previews) + "</section>"
