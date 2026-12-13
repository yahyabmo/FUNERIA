"""Figure de la brique 2 (modèle qui génère les prompts), pipeline final de la brique 4.

python -m funeria.proposer.figures_brique2

En haut : os retrouvés sur R1 + R2 contre le GT plein (134 os) pour chaque générateur de
prompts, une barre par graine, et la part de bonnes boîtes sur les coupes clés
(`diag_prompts`, diag_b2.json). En dessous : une coupe de test de R2, ancien modèle retenu
(ResNet34 de zéro) contre le nouveau (petit U-Net de zéro).
"""
from __future__ import annotations
import json
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .bilan_plein import load_solids, score_run
from .common import HOLDOUT, OUT_ROOT
from .figures import colorize
from .figures_option_a import GREEN, GREY, RED, paint, status

PREFIX = "unet_p8_box_cl10_"
# (nom affiché, modèle diag_prompts, runs graine 0 et 1)
MODELS = [("ResNet34 de zéro\n(retenu jusqu'ici)", "unet_resnet34_none_plein", ["brique4", "b2_none_s1"]),
          ("ResNet34\nImageNet", "unet_resnet34_imagenet_plein", ["b2_imagenet", "b2_imagenet_s1"]),
          ("ResNet34 ImageNet\n2 étages gelés", "unet_resnet34_imagenet_plein_gel2", ["b2_imagenet_gel2"]),
          ("ResNet34\nauto-supervisé", "unet_resnet34_none_plein_ssl", ["b2_ssl"]),
          ("Petit U-Net\nauto-supervisé", None, ["b2_sslunet", "b2_sslunet_s1"]),
          ("Petit U-Net de zéro\n(nouveau retenu)", "unet_plein", ["b2_unet", "b2_unet_s1"])]
SHOWN = ("brique4", "b2_unet")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    solids = load_solids(["R1", "R2"])
    scores = {run: score_run(PREFIX + run, solids) for _, _, runs in MODELS for run in runs}
    boxes = {r["modele"]: r["part_bien_boite"]
             for r in json.loads((OUT_ROOT / "diag_b2.json").read_text())}
    fig = plt.figure(figsize=(18, 13))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.35, wspace=0.06)
    ax = fig.add_subplot(grid[0, :])
    colors = ["#8a94a6", "#c08a2e", "#d9b56b", "#9a7fc4", "#c4a7e7", "#1f6f9e"]
    for i, ((label, diag, runs), color) in enumerate(zip(MODELS, colors)):
        totals = [sum(v[0] for v in scores[run].values()) for run in runs]
        xs = [i - 0.18, i + 0.18][:len(runs)] if len(runs) == 2 else [i]
        bars = ax.bar(xs, totals, 0.32, color=color, edgecolor="white")
        ax.bar_label(bars, [f"{t}" for t in totals], fontsize=11)
        mean = np.mean(totals)
        cut = np.mean([sum(v[2] for v in scores[r].values()) for r in runs])
        mixed = np.mean([sum(v[3] for v in scores[r].values()) for r in runs])
        txt = f"moyenne {mean:.1f}".replace(".", ",") if len(runs) == 2 else "1 graine"
        txt += f"\n{cut:.0f} coupés, {mixed:.0f} mélangés"
        if diag in boxes:
            txt += f"\n{100 * boxes[diag]:.0f} % de bonnes boîtes"
        ax.text(i, 84, txt, ha="center", va="bottom", fontsize=10.5)
    ax.set_xticks(range(len(MODELS)), [m[0] for m in MODELS], fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_ylabel("os retrouvés sur R1 + R2 (GT plein, sur 134)", fontsize=11)
    ax.set_title("Brique 2 : quel modèle pour générer les prompts ? (une barre par graine, "
                 "pipeline final de la brique 4)", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    name = "R2"
    crop = REGIONS[name]
    z = HOLDOUT[name][len(HOLDOUT[name]) // 2]
    zl = z - crop.z[0]
    region = load_region("640", crop, with_labels=False)
    img = np.clip(np.asarray(region.image[zl], np.float32) / 235.0, 0, 1)
    region.close()
    solid = solids[name]
    a = fig.add_subplot(grid[1, 0])
    a.imshow(img, cmap="gray")
    a.set_title(f"{name} : scanner, coupe de test Z={z}", fontsize=12)
    a.axis("off")
    a = fig.add_subplot(grid[1, 1])
    a.imshow(img, cmap="gray")
    a.imshow(np.concatenate([colorize(solid[zl]), (solid[zl] > 0)[..., None] * 0.55], -1))
    a.set_title("Vérité terrain pleine", fontsize=12)
    a.axis("off")
    for c, (run, label) in enumerate(zip(SHOWN, ("ResNet34 de zéro", "Petit U-Net de zéro"))):
        pred = np.load(OUT_ROOT / name / (PREFIX + run) / "labels.npy")
        found, large = scores[run][name][:2]
        a = fig.add_subplot(grid[1, 2 + c])
        a.imshow(img, cmap="gray")
        a.imshow(paint(pred[zl], status(pred, solid)))
        a.set_title(f"{label} : {found}/{large} os", fontsize=12)
        a.axis("off")
    fig.legend(handles=[Patch(color=GREEN, label="os retrouvé"),
                        Patch(color=RED, label="mélange de plusieurs os"),
                        Patch(color=GREY, label="autre objet (morceau, os raté)")],
               loc="lower center", ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.03))
    out = OUT_ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "brique2_prompts.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("Figure :", path)


if __name__ == "__main__":
    main()
