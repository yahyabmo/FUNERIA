"""Planches de comparaison par région (coupe holdout) : scanner, GT, sorties de chaque config."""
from __future__ import annotations
import numpy as np
from ..interactive.volumes import REGIONS
from .common import HOLDOUT, OUT_ROOT, volumes
from .run_night import D_RUNS

ORDER = ["unet_seul", "unet_box_point", "unet_mask", "det_box", "det_box_point", "gt_box_point"]


def colorize(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(7)
    lut = rng.uniform(0.25, 1, (int(labels.max()) + 1, 3))
    lut[0] = 0
    return lut[labels]


def region_figure(name: str, z_global: int | None = None, extra=()):
    """`extra` : configs supplémentaires (dossiers de OUT_ROOT/<région>) ajoutées comme panneaux."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    crop = REGIONS[name]
    z = z_global if z_global is not None else HOLDOUT[name][len(HOLDOUT[name]) // 2]
    zl = z - crop.z[0]
    image, gt = volumes()
    sl = (z, slice(*crop.y), slice(*crop.x))
    img = np.clip(np.asarray(image[sl]) / 235.0, 0, 1)
    panels = [("Scanner", None), ("GT (tous les os)", np.asarray(gt[sl]))]
    for cfg in [*ORDER, *extra]:
        path = OUT_ROOT / name / cfg / "labels.npy"
        if path.exists():
            panels.append((cfg, np.load(path, mmap_mode="r")[zl]))
    d_path = next(D_RUNS.glob(f"*_{name}_D_cubes_z/run/predictions/instances.npy"), None)
    if d_path is not None:
        panels.append(("D : cubes SAM2 seul", np.load(d_path, mmap_mode="r")[zl]))
    cols = 3
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, lab) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray")
        if lab is not None:
            lab = np.asarray(lab)
            rgba = np.concatenate([colorize(lab), (lab > 0)[..., None] * 0.55], -1)
            ax.imshow(rgba)
        ax.set_title(title, fontsize=11)
    note = " (aucun prompt sur cette coupe)" if z in HOLDOUT[name] else ""
    fig.suptitle(f"{name} — coupe test Z={z}{note}", fontsize=13)
    fig.tight_layout()
    out = OUT_ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}_z{z}.png", dpi=110)
    plt.close(fig)
    return out / f"{name}_z{z}.png"


if __name__ == "__main__":
    for region in REGIONS:
        if (OUT_ROOT / region).exists():
            print(region_figure(region))
