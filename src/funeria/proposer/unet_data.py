"""Tirage des patchs 2.5D d'entraînement du U-Net, hors zones de test (R1-R3 + marge)."""
from __future__ import annotations
import numpy as np
import torch
from scipy import ndimage
from .common import SHAPE, contact_map, core_map, train_mask_2d, volumes


class Sampler:
    """Volume normalisé en uint8 en RAM ; patchs 2.5D tirés hors zones de test."""
    def __init__(self, zs, patch, seed=0, target="brut", context=1, aug="leger", frontiere=False):
        self.context, self.aug, self.frontiere = context, aug, frontiere
        image, labels = volumes()
        if target == "plein":                       # os trabéculaires bouchés (solid_volume)
            from .solid_volume import load as load_solid
            labels = load_solid()
        self.image = (np.clip(np.asarray(image) / 235.0, 0, 1) * 255).astype(np.uint8)
        self.labels = np.asarray(labels)
        self.zs, self.patch = list(zs), patch
        self.rng = np.random.default_rng(seed)
        self.masks = {}

    def mask(self, z):
        if z not in self.masks:
            self.masks[z] = train_mask_2d(z)
        return self.masks[z]

    def sample(self):
        p, (h, w) = self.patch, SHAPE[1:]
        while True:
            z = int(self.rng.choice(self.zs))
            y, x = (int(self.rng.integers(0, s - p + 1)) for s in (h, w))
            valid = self.mask(z)[y:y + p, x:x + p]
            lab = self.labels[z, y:y + p, x:x + p]
            if valid.mean() > 0.5 and (lab > 0).mean() > 0.01:
                break
        zs = [min(max(z + d, 0), SHAPE[0] - 1) for d in range(-self.context, self.context + 1)]
        img = self.image[zs, y:y + p, x:x + p].astype(np.float32) / 255
        maps = [lab > 0, core_map(lab)]
        if self.frontiere:                          # 3e sortie : frontière 3D entre deux os
            near = [self.labels[min(max(z + d, 0), SHAPE[0] - 1), y:y + p, x:x + p] for d in (-1, 1)]
            maps.append(frontier(lab, near))
        tgt = np.stack(maps).astype(np.float32)
        k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
        arrays = [np.rot90(a, k, axes=(-2, -1)) for a in (img, tgt, valid[None].astype(np.float32))]
        if flip:
            arrays = [a[..., ::-1] for a in arrays]
        img, tgt, valid = (np.ascontiguousarray(a) for a in arrays)
        if self.aug == "fort":
            return strong(img, tgt, valid, self.rng)
        img = img * self.rng.uniform(0.85, 1.15) + self.rng.normal(0, 0.03)
        return img, tgt, valid

    def batch(self, n):
        items = [self.sample() for _ in range(n)]
        return [torch.from_numpy(np.stack(v)) for v in zip(*items)]


def strong(img, tgt, valid, rng):
    """Augmentation forte (consigne de l'encadrant, 11/12) : rotation quelconque, contraste
    (gamma), gain, décalage et bruit par pixel ; ni déformation élastique ni cisaillement."""
    from scipy.ndimage import rotate
    angle = float(rng.uniform(-45, 45))
    turn = lambda a, order: rotate(a, angle, axes=(-1, -2), reshape=False, order=order, mode="constant")
    img = turn(img, 1)
    tgt = turn(tgt, 0)
    valid = turn(valid, 0)                       # coins vides hors de la perte
    img = np.clip(img, 0, 1) ** float(np.exp(rng.uniform(-0.4, 0.4)))
    img = img * rng.uniform(0.75, 1.25) + rng.normal(0, 0.05)
    img = img + rng.normal(0, rng.uniform(0, 0.06), img.shape)
    return img.astype(np.float32), np.ascontiguousarray(tgt), np.ascontiguousarray(valid)


def frontier(lab, near) -> np.ndarray:
    """Voxels d'un os qui touchent un autre os, dans la coupe ou dans une coupe voisine (z±1),
    élargis d'un pixel dans la coupe : la frontière 3D entre deux os."""
    touch = contact_map(lab)
    for other in near:
        touch |= (lab > 0) & (other > 0) & (lab != other)
    return ndimage.binary_dilation(touch, iterations=1) & (lab > 0)
