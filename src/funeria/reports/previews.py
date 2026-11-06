"""Aperçus natifs : image, union prédite et erreurs selon la même tâche que l'évaluation."""
from contextlib import ExitStack
from pathlib import Path
import shlex
import numpy as np
from ..geometry import Crop
from ..io.json_utils import read_document
from ..io.manifest import volume_spec
from ..io.tiff import TiffVolume
from ..labels import LabelSchema
from ..metrics import confusion
from ..preprocessing import IntensityWindow
from .data import Result
from .plots import figure, save


def error_colors(pred, truth, valid):
    colors = np.zeros((*pred.shape, 4), np.float32)
    colors[pred & truth & valid] = (.12, .75, .35, .85)
    colors[pred & ~truth & valid] = (.95, .2, .15, .9)
    colors[~pred & truth & valid] = (.2, .45, 1., .9)
    colors[~valid] = (.55, .55, .55, .8)
    return colors


def verify_grid(meta: dict, snapshot: dict, crop: Crop):
    cube_mode = meta.get("mode") in ("experimental_cube_memory", "automatic_z_tracking",
                                    "automatic_independent_slices")
    source_crop = Crop.from_dict(snapshot["crop"])
    crop_matches = (all(getattr(crop, axis)[0] >= getattr(source_crop, axis)[0]
                        and getattr(crop, axis)[1] <= getattr(source_crop, axis)[1]
                        for axis in "zyx") if cube_mode else crop == source_crop)
    if ((not cube_mode and meta["episode_id"] != snapshot["episode_id"])
            or meta["volume_id"] != snapshot["volume_id"] or not crop_matches
            or tuple(meta["source_shape_zyx"]) != tuple(snapshot["image"]["shape_zyx"])
            or tuple(meta["shape_zyx"]) != crop.shape):
        raise ValueError("Aperçu refusé : métadonnées de prédiction et manifeste non alignés.")


def preview_source(result: Result):
    root = result.root
    snapshot = read_document(root / "manifest_snapshot.json")
    provenance = read_document(root / "provenance.json")["files"]
    base = Path(provenance["manifest"]["path"]).parent
    crop = Crop.from_dict(result.meta["crop_bounds"])
    verify_grid(result.meta, snapshot, crop)
    spec = volume_spec(snapshot["image"], base)
    recorded = provenance["image"]
    stat = spec.path.stat()
    if stat.st_size != recorded["size_bytes"] or stat.st_mtime_ns != recorded["mtime_ns"]:
        raise ValueError("L'image a changé depuis l'inférence. Utiliser --metrics-only ou vérifier les données sources.")
    window = read_document(root / "preprocessing.json")
    transform = IntensityWindow(window["lower"], window["upper"])
    return snapshot, base, crop, spec, transform


def create_previews(result: Result, folder: Path, indices: list[int]) -> list[tuple[str, str]]:
    root = result.root
    snapshot, base, crop, spec, transform = preview_source(result)
    ann = snapshot.get("annotation")
    generated = []
    with ExitStack() as stack:
        image = stack.enter_context(TiffVolume(spec))
        gt = stack.enter_context(TiffVolume(volume_spec(ann, base))) if ann else None
        validity = stack.enter_context(TiffVolume(volume_spec(ann["validity"], base))) if ann and ann.get("validity") else None
        if (gt and gt.shape != image.shape) or (validity and validity.shape != image.shape):
            raise ValueError("Image, annotations et validité doivent partager leur grille.")
        masks = np.load(root / "predictions/object_masks.npy", mmap_mode="r", allow_pickle=False)
        stack.callback(masks._mmap.close)
        if masks.shape != (len(result.meta["object_ids"]), *crop.shape):
            raise ValueError("Forme des masques incompatible avec les métadonnées.")
        for z in indices:
            local = crop.local_z(z)
            raw_masks = masks[:, local]
            if not np.isin(raw_masks, [0, 1]).all():
                raise ValueError("Masques prédits non binaires.")
            pred = raw_masks.astype(bool).any(axis=0)
            background = transform.rgb(image.plane(z, crop))
            truth = valid = None
            if gt:
                schema = LabelSchema.from_dict(ann["labels"])
                raw = gt.plane(z, crop)
                valid_raw = validity.plane(z, crop) if validity else None
                if valid_raw is not None and not np.isin(valid_raw, [0, 1]).all():
                    raise ValueError("Validité non binaire.")
                foreground, valid = schema.decode(raw, None if valid_raw is None else valid_raw.astype(bool))
                if ann.get("task", "prompted") == "prompted":
                    mapping = {int(k): v for k, v in ann.get("object_labels", {}).items()}
                    if any(oid not in mapping for oid in result.meta["object_ids"]):
                        raise ValueError("Correspondance GT manquante pour l'aperçu.")
                    values = [v for oid in result.meta["object_ids"] for v in mapping[oid]]
                    truth = np.isin(raw, values)
                elif ann["task"] == "foreground":
                    truth = foreground
                else:
                    raise ValueError("Tâche d'annotation inconnue.")
                counts = confusion(pred, truth, valid)
                rows = [r for r in result.slices if r["target"] == "union" and int(r["z"]) == z]
                if not rows or any(getattr(counts, key) != int(rows[0][key]) for key in ("tp", "fp", "fn", "tn")):
                    raise ValueError(f"Z={z} : pixels actuels et métriques archivées diffèrent. "
                                     "Vérifier les annotations ou utiliser --metrics-only.")
            fig = figure(12, 3.6)
            axes = fig.subplots(1, 3 if gt else 2)
            for ax in axes:
                ax.imshow(background, interpolation="nearest")
                ax.set_axis_off()
            axes[0].set_title(f"Image — Z={z}")
            overlay = np.zeros((*pred.shape, 4))
            overlay[pred] = (1., .65, 0., .65)
            axes[1].imshow(overlay, interpolation="nearest")
            axes[1].set_title("Union prédite (orange)")
            if gt:
                axes[2].imshow(error_colors(pred, truth, valid), interpolation="nearest")
                axes[2].set_title("Vert : correct · rouge : FP · bleu : FN")
            label = "holdout" if z in result.meta.get("holdout_z", []) else (
                "support" if z in result.meta["support_z"] else "query")
            fig.suptitle(f"Z global {z} — {label} — crop XY conservé, pas de recalage")
            filename = f"slice_z{z}.png"
            save(fig, folder / filename)
            generated.append((filename, f"Coupe Z={z} ({label})"))
    return generated


def napari_command(result: Result, z: int) -> str:
    provenance = read_document(result.root / "provenance.json")
    manifest = provenance["files"]["manifest"]["path"]
    return shlex.join([".venv-napari/bin/python", "-m", "funeria.visualize",
                       "--manifest", manifest, "--prediction", "Instances prédites",
                       str(result.root / "predictions/instances.npy"), "--z", str(z)])
