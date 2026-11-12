"""Recréer les cartes de sélection et les exemples R2 du rapport."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import yaml


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
MANIFEST = ROOT / "examples/manifest_SP141_US2187_640_funeria.yaml"
RUNS = ROOT / "runs/zeroshot640"
REGIONS = {
    "R1": ((224, 352), (160, 480), (160, 480),
           "20261107T222150_909740Z_a71da4/001_R1_B_point_neg"),
    "R2": ((64, 192), (192, 512), (64, 384),
           "20261107T222150_909740Z_a71da4/004_R2_B_point_neg"),
    "R3": ((448, 576), (160, 480), (160, 480),
           "20261107T225800_921099Z_640cbb/001_R3_B_point_neg"),
}


def snapshot(run: str) -> tuple[list[int], dict[int, dict]]:
    data = json.loads((RUNS / run / "run/prompts_snapshot.json").read_text())
    order = data["generation"]["selected_ids"]
    objects = {obj["object_id"]: obj for obj in data["objects"]}
    if len(order) != 16 or set(order) != set(objects):
        raise ValueError(f"Sélection inattendue dans {run}.")
    return order, objects


def positive_point(obj: dict, labels: np.ndarray) -> tuple[int, int]:
    index = obj["labels"].index(1)
    x, y = obj["points"][index]
    if int(labels[obj["z"], y, x]) != obj["object_id"]:
        raise ValueError(f"Point positif hors du label {obj['object_id']}.")
    return x, y


def projection(name: str, bounds: tuple, order: list[int],
               objects: dict[int, dict], labels: np.ndarray, image: np.ndarray) -> None:
    (z0, z1), (y0, y1), (x0, x1) = bounds
    volume = np.asarray(labels[z0:z1, y0:y1, x0:x1])
    others = (volume > 0) & ~np.isin(volume, order)
    background_z = int(np.median([objects[oid]["z"] for oid in order]))
    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    ax.imshow(np.asarray(image[background_z, y0:y1, x0:x1]), cmap="gray", alpha=0.35)
    ax.imshow(np.ma.masked_where(~others.any(axis=0), np.ones((y1 - y0, x1 - x0))),
              cmap="Greys", vmin=0, vmax=2.2, alpha=0.6)
    palette = plt.get_cmap("tab20")
    for rank, oid in enumerate(order, 1):
        footprint = (volume == oid).any(axis=0)
        color = palette((rank - 1) % 20)
        ax.imshow(np.ma.masked_where(~footprint, np.ones_like(footprint)),
                  cmap=matplotlib.colors.ListedColormap([color]), alpha=0.75,
                  vmin=0, vmax=1)
        ax.contour(footprint, levels=[0.5], colors=[color], linewidths=1)
        x, y = positive_point(objects[oid], labels)
        px, py = x - x0, y - y0
        ax.plot(px, py, "o", ms=4.5, mfc="white", mec="black", mew=0.8)
        tx = np.clip(px + 5, 2, x1 - x0 - 20)
        ty = np.clip(py - 5, 10, y1 - y0 - 3)
        ax.text(tx, ty, str(rank), fontsize=8, weight="bold", color="black",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / f"selection_{name}.png")
    plt.close(fig)


def crop_around(mask: np.ndarray) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Masque vide sur la coupe d'ancrage.")
    width = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    side = min(min(mask.shape), width + 2 * max(10, int(width * 0.2)))
    x0 = max(0, min(int((xs.min() + xs.max()) / 2) - side // 2, mask.shape[1] - side))
    y0 = max(0, min(int((ys.min() + ys.max()) / 2) - side // 2, mask.shape[0] - side))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def examples(image: np.ndarray, labels: np.ndarray,
             order: list[int], objects: dict[int, dict]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), dpi=180)
    for column, (rank, expected_id, expected_z) in enumerate(((1, 394, 96), (13, 104, 90))):
        oid = order[rank - 1]
        obj = objects[oid]
        if (oid, obj["z"]) != (expected_id, expected_z):
            raise ValueError(f"Exemple R2 n°{rank} différent du rapport.")
        x, y = positive_point(obj, labels)
        z = obj["z"]
        raw = np.asarray(image[z, 192:512, 64:384])
        mask = np.asarray(labels[z, 192:512, 64:384]) == oid
        crop_y, crop_x = crop_around(mask)
        lo, hi = np.percentile(raw, [1, 99])
        gray = np.clip((raw[crop_y, crop_x] - lo) / (hi - lo), 0, 1)
        cropped_mask = mask[crop_y, crop_x]
        raw_ax, gt_ax = axes[2 * column:2 * column + 2]
        for ax in (raw_ax, gt_ax):
            ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        gt_ax.imshow(np.ma.masked_where(~cropped_mask, np.ones_like(cropped_mask)),
                     cmap=matplotlib.colors.ListedColormap(["#00d6d2"]),
                     alpha=0.45, vmin=0, vmax=1)
        gt_ax.plot(x - 64 - crop_x.start, y - 192 - crop_y.start,
                   "o", ms=4, mfc="white", mec="black", mew=0.8)
        raw_ax.set_title(f"N° {rank} : scanner, z={z}", fontsize=14)
        gt_ax.set_title(f"N° {rank} : GT {oid}", fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.04, top=0.83, wspace=0.03)
    fig.savefig(OUT / "selection_R2_exemples.png")
    plt.close(fig)


def main() -> None:
    manifest = yaml.safe_load(MANIFEST.read_text())
    image_path = (MANIFEST.parent / manifest["image"]["path"]).resolve()
    labels_path = (MANIFEST.parent / manifest["annotation"]["path"]).resolve()
    image, labels = tifffile.memmap(image_path), tifffile.memmap(labels_path)
    if image.shape != labels.shape or image.shape != (640, 640, 640):
        raise ValueError("Les volumes image et annotation doivent être sur la grille 640³.")
    for name, (*bounds, run) in REGIONS.items():
        order, objects = snapshot(run)
        projection(name, tuple(bounds), order, objects, labels, image)
        if name == "R2":
            examples(image, labels, order, objects)
    print(f"Figures de sélection générées dans {OUT}")


if __name__ == "__main__":
    main()
