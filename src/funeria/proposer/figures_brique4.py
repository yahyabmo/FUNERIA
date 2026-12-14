"""Figure de la brique 4 (gestion des labels) : fusion avant séparation, puis séparation 3D.

python -m funeria.proposer.figures_brique4

En haut : os retrouvés sur R1 + R2 contre le GT plein (134 os) à chaque étape, avec les os
coupés et les objets mélangés, et les deux plafonds mesurés par `diag_contact3d` (fusion
parfaite, séparation parfaite). En dessous : une coupe de test par région, colorée comme
figures_option_a (vert retrouvé, rouge mélange, gris autre).
Nécessite les morceaux SAM2 gardés (run_stride --save-tracks) des deux runs.
"""
from __future__ import annotations
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from . import unet
from .common import HOLDOUT, OUT_ROOT, volumes
from .evaluate import evaluate, solid_labels
from .figures import colorize
from .figures_bilan import fuse
from .figures_option_a import GREEN, GREY, RED, paint, status
from .refusion import load_tracks
from .split3d import split_objects

FUSION = (10.0, 0.3, None)           # écart interdit, IoU, inclusion (retenu le 11/12)
BASE_RUN = "unet_p8_box_cl20_r34_plein"
PRE_RUN = "unet_p8_box_cl20_r34_plein_pm06"
SPLIT = 0.3
CEILINGS = {"fusion parfaite": 62, "séparation parfaite": 88}     # diag_contact3d, 12/12
STEPS = ["Retenu le 11/12\n(U-Net plein + fusion)", "+ fusion avant\nséparation (0,6)",
         "+ séparation 3D\ndes mélanges"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    model = unet.load(OUT_ROOT / "models" / "unet_resnet34_none_plein.pt", "cuda")
    regions, res, slices = ["R1", "R2"], {s: {} for s in STEPS}, {}
    for name in regions:
        crop = REGIONS[name]
        region = load_region("640", crop, with_labels=True)
        image, gt = region.image, region.labels
        region.close()
        solid = solid_labels(gt)
        z = HOLDOUT[name][len(HOLDOUT[name]) // 2]
        zl = z - crop.z[0]
        core = unet.predict_region(model, volumes()[0], crop, device="cuda")[1]
        preds = []
        for run in (BASE_RUN, PRE_RUN):
            store, data = load_tracks(OUT_ROOT / name / run / "tracks.pkl")
            preds.append(fuse(store, data, FUSION))
        non_key = sorted(set(range(gt.shape[0])) - set(data["keys"]))
        preds.append(split_objects(preds[-1], core, SPLIT)[0])
        slices[name] = (z, np.asarray(image[zl]), np.asarray(solid[zl]), [])
        for step, pred in zip(STEPS, preds):
            ev = evaluate(pred, solid, non_key)
            res[step][name] = (ev["found_large_iou50"], ev["gt_large_objects"],
                               ev["gt_large_split_2plus"], ev["pred_merging_2plus_gt"])
            slices[name][3].append((pred[zl], status(pred, solid)))
        print(name, {s.split(chr(10))[0]: res[s][name] for s in STEPS}, flush=True)

    fig = plt.figure(figsize=(20, 15.5))
    grid = fig.add_gridspec(3, 5, height_ratios=[1.15, 1, 1], hspace=0.42, wspace=0.08)
    ax = fig.add_subplot(grid[0, 1:4])
    x = np.arange(len(STEPS))
    r1 = [res[s]["R1"][0] for s in STEPS]
    r2 = [res[s]["R2"][0] for s in STEPS]
    colors = ["#8a94a6", "#2e9e5b", "#1f6f9e"]
    ax.bar(x, r1, 0.55, color=colors, edgecolor="white")
    ax.bar(x, r2, 0.55, bottom=r1, color=colors, alpha=0.6, edgecolor="white")
    large = res[STEPS[0]]["R1"][1] + res[STEPS[0]]["R2"][1]
    ticks = []
    for i, s in enumerate(STEPS):
        tot = r1[i] + r2[i]
        cut = sum(res[s][n][2] for n in regions)
        mixed = sum(res[s][n][3] for n in regions)
        ax.text(i, tot + 1.5, f"{tot} os", ha="center", fontsize=15, weight="bold", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ticks.append(f"{s}\n{cut} os coupés, {mixed} mélangés")
        ax.text(i, r1[i] / 2, f"R1 : {r1[i]}", ha="center", va="center", color="white", fontsize=11)
        ax.text(i, r1[i] + r2[i] / 2, f"R2 : {r2[i]}", ha="center", va="center", fontsize=11)
    for (label, value), style in zip(CEILINGS.items(), (":", "--")):
        ax.axhline(value, color="#555", ls=style, lw=1.2, zorder=0)
        ax.text(len(STEPS) - 0.62, value, f"plafond {label} : {value}", ha="left",
                va="center", fontsize=10.5, color="#555", backgroundcolor="white")
    ax.set_xlim(-0.5, len(STEPS) + 0.5)
    ax.set_xticks(x, ticks, fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"os retrouvés sur R1 + R2 (GT plein, sur {large})", fontsize=11)
    ax.set_title("Brique 4 : gestion des labels (IoU ≥ 0,5, os comptés en 3D sur toute la région)", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    for r, name in enumerate(regions, start=1):
        z, img, gt2d, preds = slices[name]
        img = np.clip(img.astype(np.float32) / 235.0, 0, 1)
        a = fig.add_subplot(grid[r, 0])
        a.imshow(img, cmap="gray")
        a.set_title(f"{name} : scanner\ncoupe de test Z={z}", fontsize=12)
        a.axis("off")
        a = fig.add_subplot(grid[r, 1])
        a.imshow(img, cmap="gray")
        a.imshow(np.concatenate([colorize(gt2d), (gt2d > 0)[..., None] * 0.55], -1))
        a.set_title("Vérité terrain pleine\n(un os = une couleur)", fontsize=12)
        a.axis("off")
        for c, (step, (pred2d, kinds)) in enumerate(zip(STEPS, preds)):
            found, large_r, cut, mixed = res[step][name]
            a = fig.add_subplot(grid[r, 2 + c])
            a.imshow(img, cmap="gray")
            a.imshow(paint(np.asarray(pred2d), kinds))
            a.set_title(f"{step.replace(chr(10), ' ')}\n{found}/{large_r} os, {mixed} mélangés",
                        fontsize=11.5)
            a.axis("off")
    fig.legend(handles=[Patch(color=GREEN, label="os retrouvé"),
                        Patch(color=RED, label="mélange de plusieurs os"),
                        Patch(color=GREY, label="autre objet (morceau, os raté)")],
               loc="lower center", ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.suptitle("Brique 4 : fusion avant séparation, puis séparation 3D des objets mélangés "
                 "(U-Net plein + SAM2, P = 8, R1 + R2, R3 gardée pour la fin)", fontsize=16, y=0.93)
    out = OUT_ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "brique4_labels.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("Figure :", path)


if __name__ == "__main__":
    main()
