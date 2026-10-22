#!/usr/bin/env python3
"""Recense les valeurs réelles d'un masque dans le crop, sans leur donner de sens.

Utilise le lecteur FUNERIA installé : lecture seule et pas de chargement complet.
L'ordre spatial des axes est celui du manifeste ; cette commande ne le valide pas.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from funeria.contracts import VolumeSpec
from funeria.io.manifest import load_episode
from funeria.io.tiff import TiffVolume


def count_plane(plane: np.ndarray) -> Counter:
    if plane.dtype.kind not in "bui":
        raise ValueError("Le masque doit être entier/booléen ; aucune conversion implicite.")
    values, counts = np.unique(plane, return_counts=True)
    return Counter({int(v): int(n) for v, n in zip(values, counts)})


def entries(counts: Counter) -> list[dict]:
    return [{"value": value, "voxel_count": counts[value]} for value in sorted(counts)]


def inspect(manifest: Path, mask: Path, series: int = 0) -> dict:
    if series < 0:
        raise ValueError("L'indice de série doit être positif ou nul.")
    episode = load_episode(manifest)
    spec = VolumeSpec(mask.resolve(), episode.image.axes, episode.image.shape_zyx, series)
    total, anchor = Counter(), Counter()
    with TiffVolume(spec) as reader:
        dtype = str(reader.dtype)
        for z in range(*episode.crop.z):
            current = count_plane(reader.plane(z, episode.crop))
            total.update(current)
            if z == episode.anchor_z:
                anchor = current
    return {
        "kind": "observed_mask_values_in_crop_not_validated_label_schema",
        "manifest": str(manifest.resolve()), "mask": str(mask.resolve()),
        "series": series, "dtype": dtype,
        "axes_interpretation_from_manifest": spec.axes,
        "shape_zyx_from_manifest": spec.shape_zyx,
        "crop": episode.crop.metadata(), "anchor_z": episode.anchor_z,
        "observed_values_in_crop": entries(total),
        "observed_values_at_anchor_in_crop": entries(anchor),
        "note": "Ne prouve ni le sens des labels, ni l'exhaustivité, ni l'alignement. "
                "Ne décrit pas les voxels hors crop. La valeur 0 n'est pas interprétée.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path,
                        help="Chemin relatif au répertoire de lancement, ou absolu.")
    parser.add_argument("--series", default=0, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"La sortie existe déjà : {args.output}. Choisir un autre nom.")
    result = inspect(args.manifest, args.mask, args.series)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"Crop : {result['crop']['shape_zyx']} ; masque : {result['dtype']}")
    for key in ("observed_values_in_crop", "observed_values_at_anchor_in_crop"):
        values = [row["value"] for row in result[key]]
        suffix = " (affichage limité à 40 valeurs)" if len(values) > 40 else ""
        print(f"{key} : {len(values)} valeurs distinctes ; {values[:40]}{suffix}")
    print(f"Relevé complet sauvegardé : {args.output}")


if __name__ == "__main__":
    main()
