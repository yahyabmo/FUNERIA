"""Figure bilan : fusion avec interdictions puis U-Net ResNet34, sur R1 + R2.

python -m funeria.proposer.figures_bilan

En haut à gauche : os retrouvés à chaque étape (départ, + fusion avec interdictions,
+ U-Net ResNet34), part du volume en mélange. En haut à droite : les trois U-Net comparés
sur deux graines, avec leur Dice de validation. En dessous : une coupe de test par région,
colorée comme figures_option_a (vert retrouvé, rouge mélange, gris autre).
Nécessite les morceaux SAM2 gardés (run_stride --save-tracks) de chaque U-Net.
"""
from __future__ import annotations
import json
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .common import HOLDOUT, OUT_ROOT
from .contact import cannot_links
from .evaluate import evaluate
from .figures import colorize
from .figures_option_a import GREEN, GREY, RED, paint, status
from .merge import combine, compact, merge_groups, overlap_stats
from .refusion import load_tracks

GAP, IOU, CONTAIN = 20.0, 0.5, 0.6
TEAM = (None, 0.5, 0.8)
FUSION = (GAP, IOU, CONTAIN)
# (nom affiché, dossier du run, modèle pour le Dice)
UNETS = {
    ("U-Net d'origine", 0): ("unet_p8_box", "unet"),
    ("U-Net d'origine", 1): ("unet_p8_box_cl20_orig_s1", "unet_s1"),
    ("ResNet34 de zéro", 0): ("unet_p8_box_cl20_r34_none", "unet_resnet34_none"),
    ("ResNet34 de zéro", 1): ("unet_p8_box_cl20_r34_none_s1", "unet_resnet34_none_s1"),
    ("ResNet34 ImageNet", 0): ("unet_p8_box_cl20_r34_imagenet", "unet_resnet34_imagenet"),
}
STEPS = [("Départ\n(travail de l'équipe)", "unet_p8_box", TEAM),
         ("+ fusion avec\ninterdictions", "unet_p8_box", FUSION),
         ("+ U-Net ResNet34\n(retenu)", "unet_p8_box_cl20_r34_none", FUSION)]


def fuse(store, data, config):
    gap, iou, contain = config
    stats = overlap_stats(store, data["limits"])
    cannot = set() if gap is None else cannot_links(data["labels_by_key"], data["links"], gap)
    group = merge_groups(data["limits"], stats, iou, contain, data["links"], cannot)
    return compact(combine(store, group, data["shape"]))[0]


def score(pred, gt, non_key):
    row = evaluate(pred, gt, non_key)
    kinds = status(pred, gt)
    mixed = [p for p, k in kinds.items() if k == "melange"]
    voxels = int((pred > 0).sum())
    return row["found_large_iou50"], row["gt_large_objects"], kinds, int(np.isin(pred, mixed).sum()), voxels


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    regions = ["R1", "R2"]
    steps = {s[0]: {} for s in STEPS}      # étape -> région -> (found, large, kinds, mixed, vox)
    unets = {k: 0 for k in UNETS}          # (nom, graine) -> os retrouvés R1 + R2
    slices = {}
    for name in regions:
        region = load_region("640", REGIONS[name], with_labels=True)
        image, gt = region.image, region.labels
        region.close()
        z = HOLDOUT[name][len(HOLDOUT[name]) // 2]
        zl = z - REGIONS[name].z[0]
        slices[name] = (z, np.asarray(image[zl]), np.asarray(gt[zl]), {})
        cache = {}
        for key, (run, _) in UNETS.items():
            store, data = cache.setdefault(run, load_tracks(OUT_ROOT / name / run / "tracks.pkl"))
            non_key = sorted(set(range(gt.shape[0])) - set(data["keys"]))
            unets[key] += score(fuse(store, data, FUSION), gt, non_key)[0]
        for label, run, config in STEPS:
            store, data = cache.setdefault(run, load_tracks(OUT_ROOT / name / run / "tracks.pkl"))
            non_key = sorted(set(range(gt.shape[0])) - set(data["keys"]))
            pred = fuse(store, data, config)
            steps[label][name] = score(pred, gt, non_key)
            slices[name][3][label] = (pred[zl], steps[label][name][2])
        print(name, {k: v[name][:2] for k, v in steps.items()}, flush=True)
    print({f"{k[0]} g{k[1]}": v for k, v in unets.items()}, flush=True)
    dice = {k: json.load(open(OUT_ROOT / "models" / f"{m}.json"))["best_val_dice_fg"]
            for k, (_, m) in UNETS.items()}

    fig = plt.figure(figsize=(20, 15.5))
    grid = fig.add_gridspec(3, 5, height_ratios=[1.15, 1, 1], hspace=0.42, wspace=0.08)

    # Progression
    ax = fig.add_subplot(grid[0, 0:3])
    labels = [s[0] for s in STEPS]
    x = np.arange(len(labels))
    r1 = [steps[l]["R1"][0] for l in labels]
    r2 = [steps[l]["R2"][0] for l in labels]
    colors = ["#8a94a6", "#2e9e5b", "#1f6f9e"]
    ax.bar(x, r1, 0.55, color=colors, edgecolor="white")
    ax.bar(x, r2, 0.55, bottom=r1, color=colors, alpha=0.6, edgecolor="white")
    large = steps[labels[0]]["R1"][1] + steps[labels[0]]["R2"][1]
    for i, l in enumerate(labels):
        tot = r1[i] + r2[i]
        mixed = sum(steps[l][n][3] for n in regions) / sum(steps[l][n][4] for n in regions)
        ax.text(i, tot + 3.2, f"{tot} os", ha="center", fontsize=15, weight="bold")
        ax.text(i, tot + 0.8, f"{100 * mixed:.0f} % du volume en mélange", ha="center",
                fontsize=11, color=RED)
        ax.text(i, r1[i] / 2, f"R1 : {r1[i]}", ha="center", va="center", color="white", fontsize=11)
        ax.text(i, r1[i] + r2[i] / 2, f"R2 : {r2[i]}", ha="center", va="center", fontsize=11)
    ax.set_xticks(x, labels, fontsize=12)
    ax.set_ylim(0, max(r1[i] + r2[i] for i in x) * 1.3)
    ax.set_ylabel(f"os retrouvés sur R1 + R2 (sur {large})", fontsize=11)
    ax.set_title("Os retrouvés à chaque amélioration (IoU ≥ 0,5, os comptés en 3D sur toute la région)", fontsize=14)

    # Comparaison des U-Net
    ax2 = fig.add_subplot(grid[0, 3:5])
    names = ["U-Net d'origine", "ResNet34 de zéro", "ResNet34 ImageNet"]
    xn = np.arange(len(names))
    for g, (offset, alpha) in enumerate(((-0.18, 1.0), (0.18, 0.55))):
        vals = [unets.get((n, g)) for n in names]
        xs = [xi + offset for xi, v in zip(xn, vals) if v is not None]
        vs = [v for v in vals if v is not None]
        cs = [c for c, v in zip(("#8a94a6", "#1f6f9e", "#c08a2e"), vals) if v is not None]
        b = ax2.bar(xs, vs, 0.34, color=cs, alpha=alpha, edgecolor="white",
                    label=f"graine {g}")
        ax2.bar_label(b, [f"{v}\nDice {dice[(n, g)]:.3f}" for n, v in zip(
            [n for n, v in zip(names, vals) if v is not None], vs)], fontsize=10)
    ax2.text(2.18, 1.5, "non\nrefait", ha="center", fontsize=10, color="#777")
    ax2.set_xticks(xn, names, fontsize=11)
    ax2.set_ylim(0, max(unets.values()) * 1.35)
    ax2.set_yticklabels([])
    ax2.set_title("Quel U-Net ? Os retrouvés R1 + R2\n(tous avec la fusion avec interdictions)",
                  fontsize=14)
    ax2.legend(fontsize=10, frameon=False, loc="upper left")
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.25)
        a.set_axisbelow(True)

    # Coupes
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
        a.set_title("Vérité terrain\n(un os = une couleur)", fontsize=12)
        a.axis("off")
        for c, label in enumerate(labels):
            pred2d, kinds = preds[label]
            found, large_r, _, mix, vox = steps[label][name]
            a = fig.add_subplot(grid[r, 2 + c])
            a.imshow(img, cmap="gray")
            a.imshow(paint(np.asarray(pred2d), kinds))
            a.set_title(f"{label.replace(chr(10), ' ')}\n{found}/{large_r} os, "
                        f"{100 * mix / max(vox, 1):.0f} % en mélange", fontsize=11.5)
            a.axis("off")

    fig.legend(handles=[Patch(color=GREEN, label="os retrouvé"),
                        Patch(color=RED, label="mélange de plusieurs os"),
                        Patch(color=GREY, label="autre objet (morceau, os raté)")],
               loc="lower center", ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.suptitle("Bilan : fusion avec interdictions puis U-Net ResNet34 — U-Net + SAM2, P = 8, "
                 "R1 + R2 (R3 gardée pour la fin)", fontsize=16, y=0.93)
    out = OUT_ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bilan_fusion_resnet34.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("Figure :", path)


if __name__ == "__main__":
    main()
