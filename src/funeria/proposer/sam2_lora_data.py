"""Brique 3 : exemples d'entraînement de LoRA sur SAM2 (coupe + boîte -> os plein).

python -m funeria.proposer.sam2_lora_data --samples 2400      (-> runs/proposer640/lora_data.npz)

Chaque exemple est une fenêtre 320 × 320 (la taille de R1-R3) d'une coupe annotée, prise
entièrement hors R1-R3 + marge (`train_mask_2d`), fenêtrée comme le pipeline (percentiles 1-99
sur 16 coupes de la région de 128 coupes qui l'entoure). Deux sortes de boîtes :
- « unet » : les instances du U-Net retenu (unet_plein, cœur 0,3, pré-fusion 0,6), comme dans le
  pipeline ; cible = l'os du GT plein qui occupe la majorité de l'instance ;
- « gt » : la boîte d'un os du GT plein, décalée (10 % de sa taille) et une fois sur trois rognée
  (de 50 à 100 % de son étendue), pour apprendre à rendre l'os entier depuis une boîte imparfaite.
La cible est toujours l'os entier du GT plein sur la coupe (`solid_volume`), ou le GT brut avec
`--target brut`. Blocs de validation : comme le U-Net, z // 16 % 10 == 3.
"""
from __future__ import annotations
import argparse
import numpy as np
from scipy import ndimage
from . import unet
from .common import OUT_ROOT, SHAPE, train_mask_2d, training_slices, volumes
from ..geometry import Crop
from .hierarchy import merge_keys
from .stride import slice_labels

SIZE = 320
MIN_AREA = 200


def window_frame(image, z, y, x) -> np.ndarray:
    """Coupe fenêtrée en uint8 comme `fit_window` : percentiles 1-99 sur 16 coupes de la
    région de 128 coupes centrée sur z (même XY)."""
    z0 = int(np.clip(z - 64, 0, SHAPE[0] - 128))
    zs = np.unique(np.linspace(z0, z0 + 127, 16).astype(int))
    sample = np.concatenate([np.asarray(image[k, y:y + SIZE, x:x + SIZE]).ravel() for k in zs])
    lo, hi = np.percentile(sample.astype(np.float32), [1, 99])
    plane = (np.asarray(image[z, y:y + SIZE, x:x + SIZE], np.float32) - lo) / max(hi - lo, 1e-6)
    return np.rint(np.clip(plane, 0, 1) * 255).astype(np.uint8)


def jitter(box, rng):
    y0, x0, y1, x1 = box
    h, w = y1 - y0, x1 - x0
    if rng.random() < 1 / 3:                       # boîte partielle
        fh, fw = rng.uniform(0.5, 1.0, 2)
        y0 += rng.uniform(0, 1 - fh) * h
        x0 += rng.uniform(0, 1 - fw) * w
        y1, x1 = y0 + fh * h, x0 + fw * w
    dy, dx = rng.normal(0, 0.1 * h, 2), rng.normal(0, 0.1 * w, 2)
    y0, y1, x0, x1 = y0 + dy[0], y1 + dy[1], x0 + dx[0], x1 + dx[1]
    y0, y1 = sorted((float(np.clip(y0, 0, SIZE - 1)), float(np.clip(y1, 0, SIZE - 1))))
    x0, x1 = sorted((float(np.clip(x0, 0, SIZE - 1)), float(np.clip(x1, 0, SIZE - 1))))
    return [x0, y0, max(x1, x0 + 2), max(y1, y0 + 2)]           # XYXY, comme SAM2


def build(samples, seed=0, target="plein", device="cuda"):
    from .solid_volume import load as load_solid
    image, raw = volumes()
    labels = load_solid() if target == "plein" else raw
    model = unet.load(OUT_ROOT / "models" / "unet_plein.pt", device)
    rng = np.random.default_rng(seed)
    zs = training_slices(raw)
    frames, masks, prompts, split = [], [], [], []
    while len(frames) < samples:
        z = int(rng.choice(zs))
        y, x = (int(rng.integers(0, s - SIZE + 1)) for s in SHAPE[1:])
        if not train_mask_2d(z)[y:y + SIZE, x:x + SIZE].all():
            continue
        lab = np.asarray(labels[z, y:y + SIZE, x:x + SIZE]).astype(np.uint16)
        if (lab > 0).mean() < 0.05:
            continue
        k = len(frames)
        prob = unet.predict_region(model, image, Crop((z, z + 1), (y, y + SIZE), (x, x + SIZE)),
                                   device=device, zs=[z])
        inst = merge_keys(slice_labels(prob, 0.5, 0.3), prob, 0.6, relative=True)[0]
        for i, sl in enumerate(ndimage.find_objects(inst), start=1):
            if sl is None:
                continue
            part = lab[sl][inst[sl] == i]
            ids, counts = np.unique(part[part > 0], return_counts=True)
            if part.size < MIN_AREA or not len(ids) or counts.max() < 0.5 * part.size:
                continue
            prompts.append((k, sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1,
                            int(ids[counts.argmax()]), 0))
        sizes = np.bincount(lab.ravel())
        for g, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is not None and sizes[g] >= MIN_AREA:
                box = (sl[0].start, sl[1].start, sl[0].stop - 1, sl[1].stop - 1)
                prompts.append((k, *jitter(box, rng), g, 1))
        frames.append(window_frame(image, z, y, x))
        masks.append(lab)
        split.append((z // 16) % 10 == 3)
        if len(frames) % 200 == 0:
            print(len(frames), "coupes,", len(prompts), "boîtes", flush=True)
    return (np.stack(frames), np.stack(masks), np.array(prompts, np.float32), np.array(split))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=2400)
    parser.add_argument("--target", choices=("plein", "brut"), default="plein")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    f, m, p, s = build(args.samples, args.seed, args.target)
    path = OUT_ROOT / f"lora_data_{args.target}.npz"
    np.savez_compressed(path, frames=f, masks=m, prompts=p, val=s)
    print("Écrit :", path, f.shape, len(p), "boîtes,", int(s.sum()), "coupes de validation")
