"""Figure de l'option A : fusion de l'équipe, fusion avec interdictions, fusion oracle.

python -m funeria.proposer.figures_option_a [--gap 20 --iou 0.5 --contain 0.6]

En haut : os retrouvés et objets qui mélangent plusieurs os, par région (R1, R2).
En dessous : une coupe de test par région (coupe holdout centrale, sans prompt). Chaque objet
prédit est coloré selon son statut en 3D : vert = os retrouvé (IoU >= 0,5 avec un os GT
d'au moins 1000 voxels), rouge = mélange (couvre >= 20 % de deux os GT ou plus), gris = autre. Le graphique de
droite donne la part du volume prédit qui appartient à un mélange (plus parlante que leur nombre).
Nécessite les morceaux SAM2 gardés (run_stride --save-tracks).
"""
from __future__ import annotations
import argparse
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .common import HOLDOUT, OUT_ROOT
from .contact import cannot_links
from .diag_fusion import oracle_merge
from .evaluate import LARGE, evaluate, overlaps
from .figures import colorize
from .merge import combine, compact, merge_groups, overlap_stats
from .refusion import load_tracks

GREEN, RED, GREY = (0.20, 0.80, 0.35), (0.92, 0.22, 0.20), (0.55, 0.62, 0.75)


def status(pred: np.ndarray, gt: np.ndarray) -> dict[int, str]:
    """{objet prédit: 'trouve' | 'melange' | 'autre'} selon les mêmes règles que `evaluate`."""
    p_ids, g_ids, inter, iou, p_size, g_size = overlaps(pred, gt)
    out = {int(p): "autre" for p in p_size}
    covered = {}
    for p, g, n, v in zip(p_ids, g_ids, inter, iou):
        if n >= 0.2 * g_size[g]:
            covered.setdefault(int(p), set()).add(int(g))
    for p, gs in covered.items():
        if len(gs) >= 2:
            out[p] = "melange"
    for p, g, v in zip(p_ids, g_ids, iou):
        if v >= 0.5 and g_size[g] >= LARGE and out[int(p)] != "melange":
            out[int(p)] = "trouve"
    return out


def paint(labels2d: np.ndarray, kinds: dict[int, str]) -> np.ndarray:
    rgba = np.zeros((*labels2d.shape, 4))
    for kind, color, alpha in (("autre", GREY, 0.45), ("trouve", GREEN, 0.7), ("melange", RED, 0.7)):
        ids = [p for p, k in kinds.items() if k == kind]
        sel = np.isin(labels2d, ids)
        rgba[sel] = (*color, alpha)
    # contours entre objets voisins pour distinguer deux objets de même couleur
    edge = np.zeros(labels2d.shape, bool)
    edge[1:] |= labels2d[1:] != labels2d[:-1]
    edge[:, 1:] |= labels2d[:, 1:] != labels2d[:, :-1]
    rgba[edge & (labels2d > 0)] = (1, 1, 1, 0.9)
    return rgba


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"])
    parser.add_argument("--run", default="unet_p8_box")
    parser.add_argument("--gap", type=float, default=20.0)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--contain", type=float, default=0.6)
    args = parser.parse_args(argv)
    if "R3" in args.regions:
        parser.error("R3 est réservée au chiffre final.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    configs = [("Fusion de l'équipe", None, 0.5, 0.8),
               (f"Fusion A (interdictions {args.gap:g} px)", args.gap, args.iou, args.contain)]
    rows = []
    for name in args.regions:
        store, data = load_tracks(OUT_ROOT / name / args.run / "tracks.pkl")
        region = load_region("640", REGIONS[name], with_labels=True)
        image, gt = region.image, region.labels
        region.close()
        keys = data["keys"]
        non_key = sorted(set(range(gt.shape[0])) - set(keys))
        stats = overlap_stats(store, data["limits"])
        preds = []
        for title, gap, iou, contain in configs:
            cannot = set() if gap is None else cannot_links(data["labels_by_key"], data["links"], gap)
            group = merge_groups(data["limits"], stats, iou, contain, data["links"], cannot)
            preds.append((title, compact(combine(store, group, data["shape"]))[0]))
        pieces = compact(combine(store, {o: o for o in data["limits"]}, data["shape"]))[0]
        preds.append(("Fusion parfaite (oracle)", oracle_merge(pieces, gt)))
        scores = []
        for title, pred in preds:
            row = evaluate(pred, gt, non_key)
            kinds = status(pred, gt)
            mixed = [p for p, k in kinds.items() if k == "melange"]
            share = float(np.isin(pred, mixed).sum()) / max(int((pred > 0).sum()), 1)
            scores.append((title, row["found_large_iou50"], row["gt_large_objects"],
                           row["pred_merging_2plus_gt"], kinds, share))
        z_global = HOLDOUT[name][len(HOLDOUT[name]) // 2]
        zl = z_global - REGIONS[name].z[0]
        rows.append((name, z_global, image[zl], gt[zl], preds, scores))
        print(name, [(s[0], s[1], s[3], round(s[5], 3)) for s in scores], flush=True)

    fig = plt.figure(figsize=(20, 4.2 + 4.4 * len(rows)))
    grid = fig.add_gridspec(1 + len(rows), 5, height_ratios=[0.95] + [1.0] * len(rows),
                            hspace=0.36, wspace=0.04)

    # Chiffres
    ax_found = fig.add_subplot(grid[0, 0:3])
    ax_mix = fig.add_subplot(grid[0, 3:5])
    colors = ["#8a94a6", "#2e9e5b", "#c9cdd4"]
    width = 0.26
    x = np.arange(len(rows))
    for i, title in enumerate([c[0] for c in rows[0][5]]):
        found = [r[5][i][1] for r in rows]
        mixes = [100 * r[5][i][5] for r in rows]
        counts = [r[5][i][3] for r in rows]
        hatch = "//" if i == 2 else None
        b = ax_found.bar(x + (i - 1) * width, found, width, color=colors[i], label=title,
                         hatch=hatch, edgecolor="white")
        ax_found.bar_label(b, [f"{v}/{r[5][i][2]}" for v, r in zip(found, rows)], fontsize=11)
        if i < 2:
            b = ax_mix.bar(x + (i - 0.5) * width, mixes, width, color=colors[i], edgecolor="white")
            ax_mix.bar_label(b, [f"{m:.0f} %\n({c} objets)" for m, c in zip(mixes, counts)],
                             fontsize=10)
    total = [sum(r[5][i][1] for r in rows) for i in range(3)]
    ax_found.set_xticks(x, [r[0] for r in rows], fontsize=12)
    ax_found.set_ylabel("os retrouvés (IoU ≥ 0,5)", fontsize=11)
    ax_found.set_title(f"Os retrouvés — total R1 + R2 : équipe {total[0]}, "
                       f"fusion A {total[1]}, plafond oracle {total[2]}", fontsize=13)
    ax_found.legend(fontsize=10, loc="upper left", frameon=False)
    ax_found.set_ylim(0, max(total) * 0.75)
    ax_mix.set_xticks(x, [r[0] for r in rows], fontsize=12)
    ax_mix.set_title("Volume prédit pris dans un mélange de ≥ 2 os", fontsize=13)
    ax_mix.set_ylabel("% des voxels prédits", fontsize=11)
    ax_mix.set_ylim(0, max(100 * r[5][i][5] for r in rows for i in range(2)) * 1.3)
    for ax in (ax_found, ax_mix):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    # Coupes
    for r, (name, z, img, gt2d, preds, scores) in enumerate(rows, start=1):
        img = np.clip(np.asarray(img, np.float32) / 235.0, 0, 1)
        ax = fig.add_subplot(grid[r, 0])
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{name} : scanner\ncoupe de test Z={z}", fontsize=12)
        ax.axis("off")
        ax = fig.add_subplot(grid[r, 1])
        ax.imshow(img, cmap="gray")
        ax.imshow(np.concatenate([colorize(np.asarray(gt2d)), (gt2d > 0)[..., None] * 0.55], -1))
        ax.set_title("Vérité terrain\n(un os = une couleur)", fontsize=12)
        ax.axis("off")
        for c, ((title, pred), (_, found, large, mix, kinds, share)) in enumerate(zip(preds, scores)):
            ax = fig.add_subplot(grid[r, 2 + c])
            ax.imshow(img, cmap="gray")
            ax.imshow(paint(np.asarray(pred[z - REGIONS[name].z[0]]), kinds))
            short = ("Équipe", f"Fusion A ({args.gap:g} px)", "Oracle")[c]
            ax.set_title(f"{short} : {found}/{large} os\n{100 * share:.0f} % du volume en mélange",
                         fontsize=12)
            ax.axis("off")

    fig.legend(handles=[Patch(color=GREEN, label="os retrouvé"),
                        Patch(color=RED, label="mélange de plusieurs os"),
                        Patch(color=GREY, label="autre objet (morceau, os raté)")],
               loc="lower center", ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.suptitle("Option A : fusion avec interdictions (cannot-link) — U-Net + SAM2, P = 8, "
                 "coupes de test sans prompt", fontsize=15, y=0.93)
    out = OUT_ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "option_A.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("Figure :", path)


if __name__ == "__main__":
    main()
