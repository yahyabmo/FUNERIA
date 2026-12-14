"""Chiffres et images du document « parcours » : chaque version du pipeline retenu, de l'équipe
(13/11) à la fin des briques 2 et 4 (13/12), mesurée de la même façon.

python -m funeria.proposer.parcours

Écrit runs/proposer640/figures/parcours/ : parcours.json (os trouvés GT plein et GT brut, os
coupés, objets mélangés, R1 + R2), une image par version de la coupe de test R1 Z=296, et les
images du schéma du pipeline (coupe clé R1 Z=292 : scanner, U-Net, instances, boîtes, résultat).
Nécessite les morceaux SAM2 gardés (tracks.pkl) de chaque run.
"""
from __future__ import annotations
import json
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from . import unet
from .common import OUT_ROOT, volumes
from .evaluate import evaluate, overlaps, solid_labels
from .figures import colorize
from .figures_bilan import fuse
from .figures_option_a import paint, status
from .refusion import load_tracks
from .split3d import split_objects
from .stride import slice_labels

M = OUT_ROOT / "models"
# (clé, run gardé, fusion (écart, IoU, inclusion), U-Net de la séparation 3D ou None)
VERSIONS = [
    ("v0", "unet_p8_box", (None, 0.5, 0.8), None),
    ("v1", "unet_p8_box", (20.0, 0.5, 0.6), None),
    ("v2", "unet_p8_box_cl20_r34_none", (20.0, 0.5, 0.6), None),
    ("v3", "unet_p8_box_cl20_r34_plein", (20.0, 0.5, 0.6), None),
    ("v4", "unet_p8_box_cl20_r34_plein", (10.0, 0.3, None), None),
    ("v5", "unet_p8_box_cl20_r34_plein_pm06", (10.0, 0.3, None), None),
    ("v6", "unet_p8_box_cl20_r34_plein_pm06", (10.0, 0.3, None), "unet_resnet34_none_plein"),
    ("v7", "unet_p8_box_cl10_b2_unet_tracks", (10.0, 0.3, None), "unet_plein"),
]
TEST_Z, KEY_Z = 296, 292          # coupe de test (hors coupes clés) et coupe clé, R1


def same_colors(pred, gt) -> np.ndarray:
    """IDs pour une image « un os, une couleur » : un objet qui retrouve un os (IoU 3D >= 0,5)
    prend l'ID de cet os, donc sa couleur dans l'image du GT ; les autres, des IDs au-delà."""
    p_ids, g_ids, _, iou, p_size, _ = overlaps(pred, gt)
    lut = np.zeros(int(pred.max()) + 1, np.int64)
    top = int(gt.max())
    for p, g, v in zip(p_ids, g_ids, iou):
        if v >= 0.5:
            lut[int(p)] = int(g)
    for p in sorted(int(q) for q in p_size):
        if not lut[p]:
            top += 1
            lut[p] = top
    return lut


def save(path, rgb, scale=3):
    from PIL import Image
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST).save(path)


def over(gray, rgba):
    base = np.repeat(gray[..., None], 3, -1)
    a = rgba[..., 3:4]
    return base * (1 - a) + rgba[..., :3] * a


def main():
    out = OUT_ROOT / "figures" / "parcours"
    out.mkdir(parents=True, exist_ok=True)
    cores, data, preds_r1 = {}, {}, {}
    for name in ("R1", "R2"):
        crop = REGIONS[name]
        region = load_region("640", crop, with_labels=True)
        image, gt = region.image, region.labels
        region.close()
        solid = solid_labels(gt)
        for key, run, fusion, split in VERSIONS:
            store, tracks = load_tracks(OUT_ROOT / name / run / "tracks.pkl")
            non_key = sorted(set(range(gt.shape[0])) - set(tracks["keys"]))
            pred = fuse(store, tracks, fusion)
            if split:
                if (name, split) not in cores:
                    model = unet.load(M / f"{split}.pt", "cuda")
                    cores[name, split] = unet.predict_region(model, volumes()[0], crop)[1]
                pred = split_objects(pred, cores[name, split], 0.3)[0]
            full, raw = evaluate(pred, solid, non_key), evaluate(pred, gt, non_key)
            kinds = status(pred, solid)
            mixed_ids = [p for p, k in kinds.items() if k == "melange"]
            vox = np.bincount(pred.ravel().astype(np.int64))
            row = data.setdefault(key, {})
            row[name] = {"trouves": full["found_large_iou50"], "os": full["gt_large_objects"],
                         "trouves_brut": raw["found_large_iou50"], "os_brut": raw["gt_large_objects"],
                         "coupes": full["gt_large_split_2plus"], "melanges": full["pred_merging_2plus_gt"],
                         "objets": full["pred_objects"],
                         "vox_melange": int(vox[mixed_ids].sum()), "vox": int(vox[1:].sum())}
            print(name, key, row[name], flush=True)
            if name == "R1":
                zl = TEST_Z - crop.z[0]
                preds_r1[key] = (pred[zl].copy(), kinds, same_colors(pred, solid)[pred[zl]])
        if name == "R1":
            zl, kl = TEST_Z - crop.z[0], KEY_Z - crop.z[0]
            gray = np.clip(np.asarray(image[zl], np.float32) / 235.0, 0, 1)
            save(out / "scanner.png", np.repeat(gray[..., None], 3, -1))
            for tag, lab in (("gt_brut", gt[zl]), ("gt_plein", solid[zl])):
                save(out / f"{tag}.png", over(gray, np.concatenate(
                    [colorize(lab), (lab > 0)[..., None] * 0.6], -1)))
            for key, (p2d, kinds, ids) in preds_r1.items():
                save(out / f"{key}.png", over(gray, paint(p2d, kinds)))
                save(out / f"{key}_os.png", over(gray, np.concatenate(
                    [colorize(ids), (ids > 0)[..., None] * 0.6], -1)))
            pipeline_images(out, image, crop, kl, preds_r1)
    (out / "parcours.json").write_text(json.dumps(data, indent=1))
    for key in data:
        tot = {k: sum(data[key][n][k] for n in data[key]) for k in data[key]["R1"]}
        print(key, tot, f"{100 * tot['vox_melange'] / tot['vox']:.0f} % du volume en mélange")
    print("Écrit :", out)


def pipeline_images(out, image, crop, kl, preds_r1):
    """Coupe clé R1 : scanner, U-Net (os, cœur), instances, boîtes (U-Net retenu, v7)."""
    from PIL import Image, ImageDraw
    model = unet.load(M / "unet_plein.pt", "cuda")
    prob = unet.predict_region(model, volumes()[0], crop, zs=[crop.z[0] + kl])
    gray = np.clip(np.asarray(image[kl], np.float32) / 235.0, 0, 1)
    save(out / "pipe_scanner.png", np.repeat(gray[..., None], 3, -1))
    heat = lambda p, c: over(gray, np.concatenate([np.ones(p.shape + (3,)) * c, p[..., None] * 0.75], -1))
    save(out / "pipe_os.png", heat(prob[0, 0], np.array([0.16, 0.43, 0.70])))
    save(out / "pipe_coeur.png", heat(prob[1, 0], np.array([0.85, 0.45, 0.10])))
    labels = slice_labels(prob, 0.5, 0.3)[0]
    save(out / "pipe_instances.png", over(gray, np.concatenate(
        [colorize(labels), (labels > 0)[..., None] * 0.6], -1)))
    img = Image.open(out / "pipe_scanner.png").convert("RGB")
    draw = ImageDraw.Draw(img)
    from scipy import ndimage
    for sl in ndimage.find_objects(labels):
        if sl is not None:
            y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            draw.rectangle([x0 * 3, y0 * 3, x1 * 3, y1 * 3], outline=(255, 196, 0), width=3)
    img.save(out / "pipe_boites.png")


if __name__ == "__main__":
    main()
