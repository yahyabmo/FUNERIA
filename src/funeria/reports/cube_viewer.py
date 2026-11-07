"""Offline native-resolution slice viewer; images only, no model or annotations."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from ..geometry import Crop
from ..io.tiff import TiffVolume
from ..preprocessing import IntensityWindow
from .html import note, write_page


def write_cube_viewer(folder: Path, image: TiffVolume, crop: Crop,
                      transform: IntensityWindow, instances: np.ndarray,
                      initial_ids: set[int], *, context_note: str | None = None,
                      object_ids: list[int] | None = None,
                      prompt_events: list[dict] | None = None) -> None:
    from matplotlib import colormaps
    assets = folder / "viewer_assets"
    assets.mkdir()
    palette = (colormaps["tab20"](np.arange(20))[:, :3] * 255).round().astype(np.uint8)
    frames = []
    if object_ids is not None and (len(set(object_ids)) != len(object_ids) or any(
            type(oid) is not int or oid <= 0 for oid in object_ids)):
        raise ValueError("Identifiants de visualisation positifs et distincts requis.")
    object_indices = {oid: index + 1 for index, oid in enumerate(object_ids or [])}
    for local, z in enumerate(range(*crop.z)):
        labels = instances[local]
        visible = [int(oid) for oid in np.unique(labels) if oid]
        encoded = np.zeros(labels.shape, np.uint32)
        for oid in visible:
            if oid not in object_indices:
                object_indices[oid] = len(object_indices) + 1
            encoded[labels == oid] = object_indices[oid]
        if len(object_indices) >= 2**24:
            raise ValueError("Trop d'IDs pour le codage RGB du visualiseur.")
        background = transform.rgb(image.plane(z))
        rgba = np.zeros((*labels.shape, 4), np.uint8)
        rgba[..., :3] = palette[labels % 20]
        rgba[..., 3] = np.where(labels > 0, 255, 0)
        cohort = rgba.copy()
        cohort[..., :3] = (255, 153, 38)
        cohort[np.isin(labels, list(initial_ids)), :3] = (48, 213, 135)
        codes = np.stack([(encoded >> shift) & 255 for shift in (16, 8, 0)], axis=-1).astype(np.uint8)
        names = {key: f"viewer_assets/{key}_{z}.png" for key in ("image", "ids", "cohorts", "labels")}
        for key, pixels in (("image", background), ("ids", rgba), ("cohorts", cohort), ("labels", codes)):
            Image.fromarray(pixels).save(folder / names[key])
        frames.append({"z": z, **names, "initial": [oid for oid in visible if oid in initial_ids],
                       "new": [oid for oid in visible if oid not in initial_ids]})
    points_by_z: dict[int, list[dict]] = {}
    for event in prompt_events or []:
        if event["kind"] not in ("discovery_point", "mask_anchor") or event["axis"] not in "zyx":
            raise ValueError("Type ou axe de prompt du visualiseur invalide.")
        for point in event["points_zyx"]:
            if (len(point) != 3 or any(type(value) is not int for value in point)
                    or any(not getattr(crop, a)[0] <= value < getattr(crop, a)[1]
                           for a, value in zip("zyx", point))):
                raise ValueError("Coordonnees de prompt hors du crop.")
            z, y, x = point
            points_by_z.setdefault(z, []).append({
                "x": x - crop.x[0], "y": y - crop.y[0],
                "kind": event["kind"], "axis": event["axis"], "cube": event["cube"]})
    data = {"frames": frames, "crop": crop.metadata()["crop_bounds"],
            "width": image.shape[2], "height": image.shape[1],
            "objectIds": list(object_indices), "promptsByZ": points_by_z}
    write_viewer_page(folder, data, context_note)


def write_viewer_page(folder: Path, data: dict, context_note: str | None = None) -> None:
    """Render HTML independently of the native PNG assets."""
    body = """<section><h2>Explorer les coupes</h2>"""
    if context_note:
        body += note(context_note, True)
    body += note("Gauche : coupe complete, cadre cyan = region exploree. Droite : region exploree "
                 "avec predictions. Hors cadre = non traite, pas absence d'os. "
                 "Vert = IDs initiaux ; orange = IDs ajoutes ensuite. "
                 "Les IDs sont provisoires, pas des os anatomiques valides.", True)
    body += """
    <style>
    .controls{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:14px 0}
    .controls input[type=range]{min-width:140px;flex:1}
    button,select{padding:8px;font:inherit}.views{display:grid;grid-template-columns:1fr 1fr;gap:12px}
    canvas{width:100%;height:auto;background:#000;image-rendering:pixelated}
    .views figure{margin:0;min-width:0}.detail-window{overflow:auto;background:#000}
    #slice-status{font-weight:600}#load-error{color:#a01818}
    @media(max-width:650px){.views{grid-template-columns:1fr}}
    </style>
    <div class="controls">
      <button id="play" type="button">Lecture</button>
      <label for="slice">Coupe Z</label><input id="slice" type="range" min="0" value="0">
      <output id="slice-status" aria-live="polite"></output>
    </div>
    <div class="controls">
      <label for="mode">Affichage</label><select id="mode">
        <option value="cohorts">Initiaux / ajoutes ensuite</option>
        <option value="ids">Couleur par ID (cycle de 20)</option>
        <option value="image">Image seule</option>
      </select>
      <label for="opacity">Opacite</label>
      <input id="opacity" type="range" min="0" max="100" value="65">
      <label for="object">Isoler un ID</label><select id="object"><option value="all">Tous les IDs</option></select>
      <label for="zoom">Zoom d'affichage</label><select id="zoom">
        <option value="1">1x</option><option value="2">2x</option>
        <option value="4">4x</option><option value="8">8x</option>
      </select>
    </div>
    <div class="controls">
      <label><input id="show-points" type="checkbox"> Points SAM2 de decouverte (magenta)</label>
      <label><input id="show-masks" type="checkbox"> Reperes des masques de propagation (croix cyan)</label>
    </div>
    <p>Les croix indiquent un pixel interieur du masque transmis a SAM2, pas un prompt point.
       Les points de decouverte incluent aussi les propositions rejetees ; ils ne suivent pas le filtre par ID.</p>
    <p id="load-error" role="alert"></p>
    <div class="views">
      <figure><canvas id="context"></canvas><figcaption>Contexte : coupe complete du TIFF</figcaption></figure>
      <figure><div id="detail-window" class="detail-window"><canvas id="detail"></canvas></div>
        <figcaption>Region exploree : pixels natifs sans lissage. Zoom d'affichage uniquement,
        centre sur l'ID filtre (repere jaune a gauche). Les predictions ne changent pas.</figcaption></figure>
    </div>
    <p id="visible-ids"></p>
    <noscript>Activer JavaScript pour naviguer ; les apercus statiques restent dans le rapport principal.</noscript>
    </section>"""
    payload = json.dumps(data).replace("<", "\\u003c")
    script = Path(__file__).with_name("cube_viewer.js").read_text(encoding="utf-8")
    body += f'<script type="application/json" id="viewer-data">{payload}</script><script>{script}</script>'
    write_page(folder / "viewer.html", "Exploration de l'urne", body)
