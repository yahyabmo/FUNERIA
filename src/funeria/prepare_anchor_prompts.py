#!/usr/bin/env python3
"""Un point positif par cible, genere seulement depuis la coupe d'ancrage.

A lancer dans l'environnement du paquet FUNERIA V2. Aucun modele n'est appele.
C'est un protocole de prompts simules depuis une annotation, pas une detection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from funeria.io.manifest import load_episode, volume_spec
from funeria.io.tiff import TiffVolume
from funeria.labels import LabelSchema


def interior_xy(region: np.ndarray) -> tuple[int, int]:
    """Centre de pixel le plus eloigne du fond, dans une region 2D non vide."""
    if region.ndim != 2 or not region.any():
        raise ValueError("La cible doit etre presente dans la coupe et le crop.")
    # Le padding traite les bords du crop comme des limites, meme si tout est vrai.
    distances = distance_transform_edt(np.pad(region.astype(bool), 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distances)), region.shape)
    return int(x), int(y)


def prepare(manifest: Path) -> tuple[Path, dict]:
    """Lit un plan du masque (et, si declare, de validite), jamais le volume 3D."""
    episode = load_episode(manifest)
    annotation = episode.annotation
    if annotation is None or annotation.get("task") != "prompted":
        raise ValueError("Une annotation avec task: prompted est requise.")
    mapping = annotation.get("object_labels", {})
    if not mapping:
        raise ValueError("Renseigner annotation.object_labels avant la generation.")
    schema = LabelSchema.from_dict(annotation["labels"])
    selected = [v for values in mapping.values() for v in values]
    if (not selected or any(type(v) is not int for v in selected)
            or len(selected) != len(set(selected))
            or not set(selected).issubset(schema.foreground)):
        raise ValueError("Correspondances non disjointes ou hors foreground.")
    base = episode.manifest_path.parent
    mask_spec = volume_spec(annotation, base)
    with TiffVolume(mask_spec) as reader:
        if reader.shape != episode.image.shape_zyx:
            raise ValueError("Grilles de l'image et du masque incompatibles.")
        raw = reader.plane(episode.anchor_z, episode.crop)
    valid = None
    if annotation.get("validity"):
        with TiffVolume(volume_spec(annotation["validity"], base)) as reader:
            if reader.shape != episode.image.shape_zyx:
                raise ValueError("Grille de validite incompatible.")
            validity = reader.plane(episode.anchor_z, episode.crop)
        if not np.isin(validity, [0, 1]).all():
            raise ValueError("Le masque de validite doit etre 0/1.")
        valid = validity.astype(bool)
    _, valid = schema.decode(raw, valid)
    objects, ids = [], set()
    for key, values in mapping.items():
        oid = int(key)
        if not values or not 0 < oid <= np.iinfo(np.uint32).max or oid in ids:
            raise ValueError("Identifiant duplique/invalide ou correspondance vide.")
        ids.add(oid)
        region = np.isin(raw, values) & valid
        if not region.any():
            raise ValueError(f"Cible {oid}, labels {values}, absente a z={episode.anchor_z}.")
        x, y = interior_xy(region)
        objects.append({"object_id": oid, "z": episode.anchor_z,
                        "origin": "simulated_from_gt",
                        "points": [[x + episode.crop.x[0], y + episode.crop.y[0]]],
                        "labels": [1]})
    document = {"schema_version": 1, "coordinates": "input_tiff_pixels_xy",
                "objects": objects,
                "generation": {"method": "max_distance_to_background_in_anchor_crop",
                               "source_mask": str(mask_spec.path), "series": mask_spec.series,
                               "source_z": episode.anchor_z,
                               "crop": episode.crop.metadata(),
                               "note": "Support GT uniquement ; aucun acces aux coupes query."}}
    return episode.prompts_path, document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    output, document = prepare(args.manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Ne jamais ecraser des prompts manuels ou un protocole deja enregistre.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"Prompts simules sauvegardes : {output}")
    for item in document["objects"]:
        print(f"  object_id={item['object_id']} ; z={item['z']} ; XY={item['points'][0]}")


if __name__ == "__main__":
    main()
