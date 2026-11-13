"""Figures et chiffres de la présentation « U-Net + SAM2 » (U-Net tous les P plans).

Relit les sorties de `python -m funeria.proposer.run_stride` (runs/proposer640/) ; le U-Net
n'est réévalué que sur les coupes clés de R1-R3, sur CPU (le GPU reste libre).
.venv/bin/python docs/rapport_unet_sam2_20261113/generate_figures.py
"""
from pathlib import Path
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

from funeria.interactive.volumes import REGIONS
from funeria.proposer import unet
from funeria.proposer.common import OUT_ROOT, contact_map, core_map, volumes
from funeria.proposer.contact import MIN_CONTACT, contacts
from funeria.proposer.evaluate import solid_labels, voxel_scores
from funeria.proposer.stride import key_slices, slice_labels

OUT = Path(__file__).resolve().parent / "figures"
STEP, FG_T, CORE_T, MIN_SEED, MIN_AREA, CONTACT_T = 8, 0.5, 0.4, 10, 50, 0.15  # défauts run_stride
Z_KEY, Z_FREE = 132, 136          # coupes R2 de la planche pipeline (clé / sans prompt)
CONFIGS = ("unet_p8_box", "unet_p8_mask", "unet3d_reference")


def colorize(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(7)
    lut = rng.uniform(0.25, 1, (int(labels.max()) + 1, 3))
    lut[0] = 0
    return lut[labels]


def show(ax, gray, labels=None, title="", alpha=0.6):
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    if labels is not None:
        ax.imshow(np.concatenate([colorize(labels), (labels > 0)[..., None] * alpha], -1))
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def tint(ax, mask, alpha=0.55):
    ax.imshow(np.ma.masked_where(~mask, np.ones(mask.shape)), alpha=alpha, vmin=0, vmax=1,
              cmap=matplotlib.colors.ListedColormap(["#FF7F0E"]))


def window(mask: np.ndarray, side: int) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    side = min(max(side, int(np.ptp(ys)) + 30, int(np.ptp(xs)) + 30), *mask.shape)
    cy, cx = (int(ys.min() + ys.max()) // 2, int(xs.min() + xs.max()) // 2)
    y0 = int(np.clip(cy - side // 2, 0, mask.shape[0] - side))
    x0 = int(np.clip(cx - side // 2, 0, mask.shape[1] - side))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def region_arrays(name):
    crop = REGIONS[name]
    image, gt = volumes()
    sl = (slice(*crop.z), slice(*crop.y), slice(*crop.x))
    return crop, np.clip(np.asarray(image[sl]) / 235.0, 0, 1), np.asarray(gt[sl])


def key_instances(crop):
    """Probabilités U-Net et instances 2D des coupes clés (mêmes réglages que run_stride)."""
    keys = key_slices(crop.shape[0], STEP)
    model = unet.load(OUT_ROOT / "models" / "unet.pt", "cpu")
    prob = unet.predict_region(model, volumes()[0], crop, device="cpu", batch=4,
                               zs=[crop.z[0] + k for k in keys])
    return keys, prob, slice_labels(prob, FG_T, CORE_T, MIN_SEED, MIN_AREA)


def split_counts(gt_plane, labels) -> dict[int, int]:
    """{os GT : nombre d'instances U-Net majoritairement dans cet os} sur une coupe."""
    sizes, out = np.bincount(labels.ravel()), {}
    for bone in np.unique(gt_plane[gt_plane > 0]):
        inside = gt_plane == bone
        if inside.sum() >= MIN_AREA:
            ids, counts = np.unique(labels[inside & (labels > 0)], return_counts=True)
            out[int(bone)] = int(sum(c >= 0.5 * sizes[i] for i, c in zip(ids, counts)))
    return out


def key_stats(gt, keys, prob, labels) -> dict:
    split = [n for k, lab in zip(keys, labels) for n in split_counts(gt[k], lab).values()]
    truth, inst = gt[keys] > 0, np.stack(labels) > 0
    return {"gt_sections": len(split), "sections_found": sum(n >= 1 for n in split),
            "sections_split_2plus": sum(n >= 2 for n in split),
            "fragments_per_found_section": float(np.mean([n for n in split if n])),
            "instances": int(sum(np.unique(lab).size - 1 for lab in labels)),
            "dice_unet_fg": voxel_scores(prob[0] > FG_T, truth)["dice"],
            "dice_instances": voxel_scores(inst, truth)["dice"],
            "precision_instances": voxel_scores(inst, truth)["precision"],
            "recall_instances": voxel_scores(inst, truth)["recall"]}


def by_distance(name, crop, gt) -> dict:
    keys = np.asarray(key_slices(crop.shape[0], STEP))
    dist = np.abs(np.arange(crop.shape[0])[:, None] - keys[None]).min(1)
    out = {}
    for cfg in CONFIGS:
        path = OUT_ROOT / name / cfg / "labels.npy"
        if path.exists():
            pred = np.load(path, mmap_mode="r")
            out[cfg] = {int(d): round(voxel_scores(np.asarray(pred[dist == d]) > 0,
                                                   gt[dist == d] > 0)["dice"], 3)
                        for d in np.unique(dist)}
    return out


def giant(name, gt) -> dict:
    """Plus gros ID fusionné : taille, part de la prédiction, os GT couverts à >= 20 %."""
    pred = np.load(OUT_ROOT / name / "unet_p8_box" / "labels.npy")
    report = json.loads((OUT_ROOT / name / "unet_p8_box" / "fusion.json").read_text())
    ids, counts = np.unique(pred[pred > 0], return_counts=True)
    big = int(ids[counts.argmax()])
    mask, sizes = pred == big, np.bincount(gt.ravel())
    bones, shared = np.unique(gt[mask & (gt > 0)], return_counts=True)
    covered = [int(b) for b, c in zip(bones, shared) if c >= 0.2 * sizes[b]]
    return {"id": big, "voxels": int(mask.sum()),
            "share_of_prediction": round(float(mask.sum() / counts.sum()), 3),
            "gt_bones_covered_20pct": len(covered), "covered": covered,
            "largest_group_candidates": max(len(v) for v in report["groups"].values()),
            "groups": len(report["groups"]), "contact_links": len(report["contacts"])}


def away_from_edge(mask, margin=8) -> bool:
    ys, xs = np.nonzero(mask)
    return min(ys.min(), xs.min(), mask.shape[0] - 1 - ys.max(), mask.shape[1] - 1 - xs.max()) >= margin


def figure_oversegmentation(img, gt, keys, labels, merged):
    """Os de la coupe clé Z_KEY découpé en le plus de fragments (hors bord de la région)."""
    k = keys.index(Z_KEY - REGIONS["R2"].z[0])
    lab, plane = labels[k], gt[keys[k]]
    counts = {b: n for b, n in split_counts(plane, lab).items() if away_from_edge(plane == b)}
    bone = max(counts, key=lambda b: (counts[b], (plane == b).sum()))
    outline = solid_labels(plane[None])[0] == bone
    ys, xs = window(outline, 150)
    panels = [("Scanner", None), ("Annotation : 1 os = 1 couleur", plane),
              (f"U-Net : {counts[bone]} fragments", lab), ("Après SAM2 + fusion", merged[keys[k]])]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, (title, value) in zip(axes, panels):
        show(ax, img[keys[k]][ys, xs], None if value is None else value[ys, xs], title)
        if value is not None:
            ax.contour(outline[ys, xs], levels=[0.5], colors="white", linewidths=1.4)
    save(fig, "sursegmentation.png")
    return ys, xs, k, counts[bone]


def borders(lab, core) -> np.ndarray:
    """Frontières entre instances voisines : blanc = fusion d'office, rouge = gardées séparées."""
    stats = contacts(lab, core)
    keep = {p for p, (n, c) in stats.items() if n >= MIN_CONTACT and c >= CONTACT_T}
    rgba = np.zeros((*lab.shape, 4))
    h, w = lab.shape
    for dy, dx in ((0, 1), (1, 0)):
        a, b = lab[:h - dy, :w - dx], lab[dy:, dx:]
        for y, x in zip(*np.nonzero((a != b) & (a > 0) & (b > 0))):
            pair = (int(min(a[y, x], b[y, x])), int(max(a[y, x], b[y, x])))
            color = (1, 1, 1, 1) if pair in keep else (1, 0.15, 0.15, 1)
            rgba[y, x] = rgba[y + dy, x + dx] = color
    grown = np.zeros_like(rgba)
    for color in ((1, 0.15, 0.15, 1), (1, 1, 1, 1)):      # le blanc (fusion) dessiné en dernier
        hit = ndimage.binary_dilation((rgba == color).all(-1))
        grown[hit] = color
    return grown


def figure_maps(img, keys, prob, labels, ys, xs, k):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    show(axes[0], img[keys[k]][ys, xs], title="Entrée : coupes z-1, z, z+1")
    for ax, channel, top, title in ((axes[1], 0, 1.0, "Sortie 1 : probabilité d'os"),
                                    (axes[2], 1, 0.8, "Sortie 2 : « cœur » de fragment")):
        ax.imshow(prob[channel, k][ys, xs], cmap="magma", vmin=0, vmax=top)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    show(axes[3], img[keys[k]][ys, xs], labels[k][ys, xs], "Instances + frontières")
    axes[3].imshow(borders(labels[k], prob[1, k])[ys, xs])
    save(fig, "unet_cartes.png")


def synthetic_fragments() -> np.ndarray:
    """A et B se touchent ; C est étranglé (deux lobes reliés par un col de 3 px)."""
    yy, xx = np.mgrid[:30, :66]
    ell = lambda cy, cx, ry, rx: ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    lab = np.zeros(yy.shape, np.int32)
    lab[ell(13, 14, 10.4, 12.4)] = 1
    lab[ell(14, 31, 5.5, 6) & (lab == 0)] = 2
    lab[ell(13, 45, 6.3, 6.3) | ell(13, 59, 4.3, 4.3) | ((abs(yy - 13) <= 1) & (xx > 45) & (xx < 59))] = 3
    return lab


def figure_core_definition(stats):
    """Définition de la cible « cœur », calculée par les fonctions de l'entraînement."""
    lab = synthetic_fragments()
    contact = contact_map(lab)
    dist = ndimage.distance_transform_edt(np.pad((lab > 0) & ~contact, 1))[1:-1, 1:-1]
    core = core_map(lab)
    peaks = ndimage.maximum(dist, lab, [1, 2, 3])
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.5))
    rgb = np.full((*lab.shape, 3), 0.93)
    for i, color in ((1, "#2366A5"), (2, "#147D75"), (3, "#B4484D")):
        rgb[lab == i] = matplotlib.colors.to_rgb(color)
    rgb[contact] = 0.1
    axes[0].imshow(rgb, interpolation="nearest")
    axes[0].set_title("Annotation $L$ et contact $C$ (noir)", fontsize=10)
    im = axes[1].imshow(np.ma.masked_where(lab == 0, dist), cmap="viridis", interpolation="nearest")
    axes[1].set_title("Distance au bord $d$ (pixels)", fontsize=10)
    fig.colorbar(im, ax=axes[1], fraction=0.03, pad=0.02, shrink=0.75, ticks=[0, 5, 10])
    im = axes[2].imshow(np.ma.masked_where(lab == 0, core), cmap="magma", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[2].contour(core, levels=[CORE_T], colors="white", linewidths=1, linestyles="--")
    axes[2].set_title("Cœur $c = d$ / max du fragment", fontsize=10)
    bar = fig.colorbar(im, ax=axes[2], fraction=0.03, pad=0.02, shrink=0.75, ticks=[0, CORE_T, 1])
    bar.ax.set_yticklabels(["0", "0,4", "1"])
    for i, name in ((1, "A"), (2, "B"), (3, "C")):
        y, x = ndimage.center_of_mass(lab == i)
        axes[0].text(x, y, name, color="white", ha="center", va="center", fontsize=12, weight="bold")
        bottom = np.nonzero((lab == i).any(1))[0].max()
        axes[1].text(x, bottom + 1.2, f"max {peaks[i - 1]:.1f}".replace(".", ","), ha="center",
                     va="top", fontsize=8)
    for ax in axes:
        ax.set_facecolor("#EDEDED")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    save(fig, "coeur_definition.png")
    seeds = ndimage.label(core > CORE_T)[0]
    stats["core_example"] = {"peaks": [round(float(p), 2) for p in peaks],
                             "neck_core": round(float(core[13, 52]), 2),
                             "seeds_per_fragment": [len(np.unique(seeds[(lab == i) & (seeds > 0)]))
                                                    for i in (1, 2, 3)]}


def figure_solid(img, gt, merged, crop):
    z = Z_FREE - crop.z[0]
    plane, solid = gt[z], solid_labels(gt[z:z + 1])[0]
    gain = {int(b): (solid == b).sum() / (plane == b).sum() for b in np.unique(plane[plane > 0])
            if (plane == b).sum() >= 400}
    bone = max(gain, key=gain.get)
    ys, xs = window(solid == bone, 110)
    panels = [("Scanner", None), ("Annotation brute", plane), ("Annotation « pleine »", solid),
              ("SAM2 + fusion", merged[z])]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, (title, value) in zip(axes, panels):
        show(ax, img[z][ys, xs], None if value is None else value[ys, xs], title)
    save(fig, "gt_plein.png")
    return {"bone": bone, "area_ratio": round(float(gain[bone]), 2)}


def figure_giant(img, gt, merged, info):
    z = Z_FREE - REGIONS["R2"].z[0]
    mask = merged == info["id"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax in axes:
        ax.imshow(img[z], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    tint(axes[0], mask.any(0), 0.45)
    palette = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
               "#bcbd22", "#ffffff", "#000080", "#7f7f7f"]     # sans orange (couleur de l'ID)
    axes[0].set_title(f"Projection en Z de l'ID le plus gros (orange)\n"
                      f"contours : les {info['gt_bones_covered_20pct']} os annotés qu'il couvre",
                      fontsize=10)
    for rank, bone in enumerate(info["covered"]):
        axes[0].contour((gt == bone).any(0), levels=[0.5], colors=[palette[rank % len(palette)]],
                        linewidths=1.1)
    tint(axes[1], mask[z], 0.6)
    axes[1].set_title(f"Coupe Z={Z_FREE} : ce même ID", fontsize=10)
    save(fig, "geant_R2.png")


def main():
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    stats = {"key_slices": {}, "dice_by_distance": {}, "giant": {}}
    figure_core_definition(stats)
    for name in REGIONS:
        crop, img, gt = region_arrays(name)
        keys, prob, labels = key_instances(crop)
        stats["key_slices"][name] = key_stats(gt, keys, prob, labels)
        stats["dice_by_distance"][name] = by_distance(name, crop, gt)
        stats["giant"][name] = giant(name, gt)
        if name == "R2":
            merged = np.load(OUT_ROOT / "R2" / "unet_p8_box" / "labels.npy")
            ys, xs, k, n = figure_oversegmentation(img, gt, keys, labels, merged)
            stats["oversegmentation_example_fragments"] = n
            figure_maps(img, keys, prob, labels, ys, xs, k)
            stats["solid_example"] = figure_solid(img, gt, merged, crop)
            figure_giant(img, gt, merged, stats["giant"]["R2"])
        print(name, json.dumps(stats["key_slices"][name]), flush=True)
    shutil.copy(OUT_ROOT / "figures" / "R2_unet_p8_box_pipeline.png", OUT / "pipeline_R2.png")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"Figures générées dans {OUT}")


if __name__ == "__main__":
    main()
