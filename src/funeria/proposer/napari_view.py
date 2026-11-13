"""Visualiser dans Napari la découverte U-Net et la propagation SAM2 sur une région.

Relit runs/proposer640/<région>/ (sorties de `run_stride`), sans charger aucun modèle :
scanner, GT, U-Net seul, U-Net + SAM2 sans fusion et fusionné, erreurs du résultat
face au GT, et détections U-Net (boîtes + points) sur les coupes clés qui ont servi de prompts.

    python -m funeria.proposer.napari_view --region R2
    python -m funeria.proposer.napari_view --region R2 --config unet_p8_mask --z 136
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from ..geometry import Crop
from ..io.comparison import disagreement
from ..interactive.volumes import REGIONS, parse_crop
from .common import LOWER, OUT_ROOT, REFERENCE, SHAPE, volumes


def run_crop(name: str, info: dict | None = None) -> Crop:
    """Bornes 640 d'une région de `run_stride` : result.json, sinon nom du dossier."""
    if info and "crop_zyx" in info:
        return Crop(*[tuple(pair) for pair in info["crop_zyx"]])
    if name in REGIONS:
        return REGIONS[name]
    if name == "FULL640":
        return Crop(*[(0, s) for s in SHAPE])
    if name.startswith("crop_"):
        return parse_crop(name[5:].replace("-", ":").replace("_", ","))
    raise ValueError(f"Région inconnue : {name}")


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def detections(report: dict | None, crop: Crop):
    """Boîtes (rectangles 3D) et points intérieurs des candidats U-Net, en coordonnées 640."""
    boxes, points, groups = [], [], []
    for cand in (report or {}).get("candidates", []):
        z = cand["z"] + crop.z[0]
        x0, y0, x1, y1 = cand["box"]
        y0, y1, x0, x1 = y0 + crop.y[0], y1 + crop.y[0], x0 + crop.x[0], x1 + crop.x[0]
        boxes.append([[z, y0, x0], [z, y0, x1], [z, y1, x1], [z, y1, x0]])
        px, py = cand["point"]
        points.append([z, py + crop.y[0], px + crop.x[0]])
        groups.append(cand["group"])
    return np.array(boxes, float), np.array(points, float), groups


def key_slices(info: dict | None, report: dict | None, crop: Crop) -> list[int]:
    local = (info or {}).get("key_indices") or {c["z"] for c in (report or {}).get("candidates", [])}
    return sorted(crop.z[0] + int(z) for z in local)


def caption(cfg: str, info: dict | None) -> str:
    if not info or "all_slices" not in info:
        return f"{cfg} : {info.get('pred_ids', '?') if info else '?'} objets (pas de GT)"
    return (f"{cfg} : {info['pred_ids']} objets | gros os GT retrouvés (IoU≥0,5) "
            f"{info['found_large_iou50']}/{info['gt_large_objects']} | "
            f"Dice {info['all_slices']['dice']:.3f}")


def load_scene(name: str, cfg: str, *, errors: bool = True) -> dict:
    """Tout ce qu'affiche la vue, sans Napari (testable)."""
    folder = OUT_ROOT / name
    if not (folder / cfg / "labels.npy").is_file():
        found = sorted(p.name for p in folder.glob("*/") if (p / "labels.npy").is_file())
        raise FileNotFoundError(f"{folder / cfg / 'labels.npy'} absent ; disponibles : {found}")
    info = read_json(folder / cfg / "result.json")
    report = read_json(folder / cfg / "fusion.json")
    crop = run_crop(name, info)
    sl = tuple(slice(*pair) for pair in (crop.z, crop.y, crop.x))
    image, gt = volumes()
    gt = np.asarray(gt[sl])
    runs = [(f"U-Net seul ({REFERENCE})", REFERENCE),
            ("U-Net + SAM2 sans fusion", f"{cfg}_sans_fusion"),
            (f"U-Net + SAM2 fusionné ({cfg})", cfg)]
    labels = []
    for title, run in runs:
        path = folder / run / "labels.npy"
        if path.is_file():
            array = np.load(path, mmap_mode="r")
            if array.shape != crop.shape:
                raise ValueError(f"{path} : forme {array.shape}, attendu {crop.shape}.")
            labels.append((title, array, read_json(folder / run / "result.json")))
    final = labels[-1][1]
    boxes, points, groups = detections(report, crop)
    return {"name": name, "cfg": cfg, "crop": crop, "image": image[sl], "gt": gt,
            "labels": labels, "boxes": boxes, "points": points, "groups": groups,
            "keys": key_slices(info, report, crop),
            "errors": disagreement(gt > 0, np.asarray(final) > 0) if errors else None}


def show(scene: dict, z: int) -> None:
    try:
        import napari
    except ImportError as exc:
        raise RuntimeError('Installer Napari : python -m pip install -e ".[visualization]"') from exc
    crop = scene["crop"]
    offset = (crop.z[0], crop.y[0], crop.x[0])
    viewer = napari.Viewer(title=f"FUNERIA — U-Net + SAM2 — {scene['name']} / {scene['cfg']}")
    viewer.add_image(scene["image"], name="Scanner", colormap="gray", translate=offset,
                     contrast_limits=(LOWER, 235.0))
    viewer.add_labels(scene["gt"], name="GT", opacity=0.5, visible=False, translate=offset)
    for index, (title, array, _) in enumerate(scene["labels"]):
        viewer.add_labels(array, name=title, opacity=0.5, translate=offset,
                          visible=index == len(scene["labels"]) - 1)
    if scene["errors"] is not None:
        from napari.utils.colormaps import DirectLabelColormap
        colors = DirectLabelColormap(color_dict={0: "transparent", 1: "red", 2: "yellow",
                                                 None: "transparent"})
        viewer.add_labels(scene["errors"], name="Erreurs : rouge=os manqué ; jaune=faux positif",
                          opacity=0.7, visible=False, translate=offset, colormap=colors)
    if len(scene["boxes"]):
        viewer.add_shapes(list(scene["boxes"]), ndim=3, shape_type="rectangle",
                          name="Détections U-Net (coupes clés)", edge_color="cyan",
                          face_color="transparent", edge_width=1)
        viewer.add_points(scene["points"], name="Prompts SAM2 (point intérieur)", size=4,
                          face_color="lime", properties={"groupe": scene["groups"]},
                          text={"string": "{groupe}", "color": "yellow", "size": 8})
    viewer.text_overlay.visible = True
    keys = set(scene["keys"])

    def update(event=None):
        current = int(round(viewer.dims.point[0]))
        kind = "coupe clé : détection U-Net → prompt SAM2" if current in keys else \
            "coupe propagée par SAM2 (aucune détection U-Net ici)"
        viewer.text_overlay.text = f"Z={current} — {kind}"
    viewer.dims.events.current_step.connect(update)
    viewer.dims.axis_labels = ("Z (640)", "Y (640)", "X (640)")
    viewer.dims.set_point(0, z)
    update()
    napari.run()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", default="R2",
                        help="Dossier de runs/proposer640 : R1, R2, R3, FULL640, crop_...")
    parser.add_argument("--config", default="unet_p8_box",
                        help="Run fusionnée (le pendant _sans_fusion est ajouté s'il existe).")
    parser.add_argument("--z", type=int, help="Coupe 640 initiale ; première coupe clé sinon.")
    parser.add_argument("--no-errors", action="store_true",
                        help="Ne pas calculer la carte d'erreurs (économise la RAM sur FULL640).")
    parser.add_argument("--check-only", action="store_true", help="Résumé sans ouvrir Napari.")
    args = parser.parse_args(argv)
    scene = load_scene(args.region, args.config, errors=not args.no_errors)
    crop = scene["crop"]
    print(f"Région {args.region} : ZYX {crop.z}, {crop.y}, {crop.x}")
    for title, _, info in scene["labels"]:
        print(" -", caption(title, info))
    print(f"{len(scene['boxes'])} détections U-Net sur {len(scene['keys'])} coupes clés : "
          f"{scene['keys']}")
    keys = [k for k in scene["keys"] if crop.z[0] <= k < crop.z[1]]
    z = args.z if args.z is not None else (keys[len(keys) // 2] if keys else sum(crop.z) // 2)
    if not crop.z[0] <= z < crop.z[1]:
        parser.error(f"--z {z} hors de la région {crop.z}.")
    if not args.check_only:
        show(scene, z)


if __name__ == "__main__":
    main()
