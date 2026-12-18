"""Données 640 communes : volumes, zones de test exclues de l'entraînement, entrées 2.5D."""
from __future__ import annotations
import numpy as np
import tifffile
from scipy import ndimage
from ..geometry import Crop
from ..interactive.volumes import REGIONS, ROOT, SOURCES, URNE

IMAGE_PATH, LABEL_PATH, SHAPE = SOURCES["640"]
LOWER, UPPER = 0.0, 235.0       # proche des fenêtres percentile 1-99 des runs zeroshot640
MARGIN = 16                     # marge (voxels) autour de R1-R3 exclue de l'entraînement
CONTEXT = 1                     # coupes voisines de part et d'autre (entrée 2.5D = 3 canaux)
HOLDOUT = {"R1": list(range(232, 352, 16)), "R2": list(range(72, 192, 16)),
           "R3": list(range(456, 576, 16))}
OUT_ROOT = ROOT / "runs" / ("proposer640" if not URNE else f"urne_{URNE}")
REFERENCE = "unet3d_reference"  # run du U-Net seul (instances 3D, toutes coupes), sans SAM2


def volumes():
    """Image float32 et GT uint16 en lecture mémoire mappée (ZYX, 640³)."""
    return (tifffile.memmap(IMAGE_PATH, mode="r"), tifffile.memmap(LABEL_PATH, mode="r"))


def normalize(array) -> np.ndarray:
    return np.clip((np.asarray(array, np.float32) - LOWER) / (UPPER - LOWER), 0, 1)


def expanded(crop: Crop, margin: int = MARGIN) -> Crop:
    return Crop(*[(max(0, a - margin), min(s, b + margin))
                  for (a, b), s in zip((crop.z, crop.y, crop.x), SHAPE)])


def excluded_boxes(margin: int = MARGIN) -> list[Crop]:
    return [expanded(c, margin) for c in REGIONS.values()]


def train_mask_2d(z: int, margin: int = MARGIN) -> np.ndarray:
    """Pixels de la coupe z utilisables pour l'entraînement (hors R1-R3 + marge)."""
    mask = np.ones(SHAPE[1:], bool)
    for box in excluded_boxes(margin):
        if box.z[0] <= z < box.z[1]:
            mask[slice(*box.y), slice(*box.x)] = False
    return mask


def stack25d(image, z: int, ys: slice = slice(None), xs: slice = slice(None)) -> np.ndarray:
    """Coupes z-1, z, z+1 normalisées -> [3, H, W] (bord répliqué)."""
    zs = [min(max(z + d, 0), SHAPE[0] - 1) for d in range(-CONTEXT, CONTEXT + 1)]
    return np.stack([normalize(image[k, ys, xs]) for k in zs])


def contact_map(labels: np.ndarray) -> np.ndarray:
    """Pixels d'os touchant un autre label d'os (frontières entre fragments), 2D."""
    contact = np.zeros(labels.shape, bool)
    for axis in (0, 1):
        a = np.moveaxis(labels, axis, 0)
        diff = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0)
        c = np.moveaxis(contact, axis, 0)
        c[1:] |= diff
        c[:-1] |= diff
    return ndimage.binary_dilation(contact, iterations=1) & (labels > 0)


def core_map(labels: np.ndarray) -> np.ndarray:
    """Distance au bord de son propre fragment, normalisée par fragment (1 = cœur), 2D."""
    inside = (labels > 0) & ~contact_map(labels)
    dist = ndimage.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
    ids = np.arange(int(labels.max()) + 1)
    peak = np.asarray(ndimage.maximum(dist, labels, ids), np.float32)
    peak[peak == 0] = 1
    return (dist / peak[labels]).astype(np.float32)


def training_slices(labels, margin: int = MARGIN, min_fg: int = 200) -> list[int]:
    """Coupes contenant assez d'os hors zones de test."""
    keep = []
    for z in range(SHAPE[0]):
        plane = np.asarray(labels[z])
        if ((plane > 0) & train_mask_2d(z, margin)).sum() >= min_fg:
            keep.append(z)
    return keep


def label_boxes(plane: np.ndarray, min_area: int = 50) -> list[tuple[int, np.ndarray]]:
    """(label, [x0, y0, x1, y1]) pour chaque label de la coupe d'aire >= min_area."""
    out = []
    for index, sl in enumerate(ndimage.find_objects(plane), start=1):
        if sl is None or int((plane[sl] == index).sum()) < min_area:
            continue
        out.append((index, np.array([sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1],
                                    np.float32)))
    return out
