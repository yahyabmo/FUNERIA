"""GT « plein » du volume 640 entier (os trabéculaires bouchés), pour entraîner le U-Net dessus.

python -m funeria.proposer.solid_volume   -> runs/proposer640/solid_640.npy (uint16, ZYX)
Même règle que evaluate.solid_labels (fermeture rayon 3 puis trous bouchés, coupe par coupe,
sans jamais empiéter sur un autre os).
"""
from __future__ import annotations
import time
import numpy as np
from .common import OUT_ROOT, volumes
from .evaluate import solid_labels

PATH = OUT_ROOT / "solid_640.npy"


def load():
    return np.load(PATH, mmap_mode="r")


if __name__ == "__main__":
    t0 = time.time()
    gt = np.asarray(volumes()[1]).astype(np.uint16)
    solid = solid_labels(gt)
    np.save(PATH, solid)
    print(f"Écrit {PATH} : {int((gt > 0).sum())} -> {int((solid > 0).sum())} voxels d'os, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
