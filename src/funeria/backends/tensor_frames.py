"""Pont RGB8 -> tenseurs SAM. Cache LRU borné pour les images, pas pour l'état SAM."""
from __future__ import annotations
from collections import OrderedDict
import numpy as np
from PIL import Image
from ..contracts import FrameSource


class TensorFrames:
    def __init__(self, frames: FrameSource, image_size: int, mean: tuple, std: tuple,
                 cache_size: int = 2):
        import torch
        if image_size < 1 or cache_size < 1:
            raise ValueError("image_size et cache_size doivent être > 0.")
        self.frames, self.size, self.capacity = frames, int(image_size), cache_size
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        import torch
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        rgb = self.frames[index]
        if rgb.dtype != np.uint8 or rgb.shape != (*self.frames.shape[1:], 3):
            raise ValueError("RGB uint8 HWC requis.")
        # Même redimensionnement PIL que les chargeurs de dossiers d'images consultés.
        resized = Image.fromarray(rgb).resize((self.size, self.size), Image.Resampling.BICUBIC)
        arr = np.array(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        tensor = (tensor - self.mean) / self.std
        self.cache[index] = tensor
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return tensor

    def clear(self):
        self.cache.clear()
