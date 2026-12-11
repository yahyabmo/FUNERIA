"""Tirage des patchs 2.5D d'entraînement du U-Net, hors zones de test (R1-R3 + marge)."""
from __future__ import annotations
import numpy as np
import torch
from .common import SHAPE, core_map, train_mask_2d, volumes


class Sampler:
    """Volume normalisé en uint8 en RAM ; patchs 2.5D tirés hors zones de test."""
    def __init__(self, zs, patch, seed=0, target="brut", context=1):
        self.context = context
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
        tgt = np.stack([lab > 0, core_map(lab)]).astype(np.float32)
        k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
        arrays = [np.rot90(a, k, axes=(-2, -1)) for a in (img, tgt, valid[None].astype(np.float32))]
        if flip:
            arrays = [a[..., ::-1] for a in arrays]
        img, tgt, valid = (np.ascontiguousarray(a) for a in arrays)
        img = img * self.rng.uniform(0.85, 1.15) + self.rng.normal(0, 0.03)
        return img, tgt, valid

    def batch(self, n):
        items = [self.sample() for _ in range(n)]
        return [torch.from_numpy(np.stack(v)) for v in zip(*items)]
