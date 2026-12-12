"""Planche « pipeline » du U-Net espacé : prompts, fusion, puis comparaison sur une coupe sans prompt.

Relit les sorties de `run_stride` (labels.npy, fusion.json, result.json), sans charger de modèle :
python -m funeria.proposer.figures_stride --region R2 --step 8 --prompt box [--z-key Z --z-other Z]
Ligne 1 : coupe clé (prompts posés ici) ; ligne 2 : coupe sans prompt. Z globaux (grille 640).
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from ..interactive.volumes import REGIONS
from .common import HOLDOUT, OUT_ROOT, REFERENCE, volumes


def load_run(name: str, cfg: str):
    folder = OUT_ROOT / name / cfg
    if not (folder / "labels.npy").exists():
        return None, None
    info = json.loads((folder / "result.json").read_text())
    return np.load(folder / "labels.npy", mmap_mode="r"), info


def caption(info: dict) -> str:
    text = f"{info['pred_ids']} objets"
    if "found_large_iou50" in info:
        text += (f" | os GT retrouvés {info['found_large_iou50']}/{info['gt_large_objects']}"
                 f" | Dice fg {info['all_slices']['dice']:.2f}")
    return text


def pick_slices(keys: list[int], n: int, z_key=None, z_other=None) -> tuple[int, int]:
    """(coupe clé, coupe sans prompt) locales : la coupe clé la plus centrale, et la coupe
    sans prompt la plus éloignée des coupes clés (à égalité, la plus centrale)."""
    mid = n // 2
    zk = min(keys, key=lambda k: abs(k - (z_key if z_key is not None else mid)))
    free = [z for z in range(n) if z not in keys] or keys
    if z_other is not None:
        return zk, min(free, key=lambda z: abs(z - z_other))
    return zk, max(free, key=lambda z: (min(abs(z - k) for k in keys), -abs(z - mid)))


def stride_figure(name: str, base: str, z_key: int | None = None, z_other: int | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from .figures import colorize
    crop = REGIONS[name]
    merged, info = load_run(name, base)
    separate, info_sep = load_run(name, base + "_sans_fusion")
    reference, info_ref = load_run(name, REFERENCE)
    report = json.loads((OUT_ROOT / name / base / "fusion.json").read_text())
    cands = report["candidates"]
    keys = sorted({c["z"] for c in cands})
    zk, zn = pick_slices(keys, crop.shape[0], None if z_key is None else z_key - crop.z[0],
                         None if z_other is None else z_other - crop.z[0])
    image, gt = volumes()
    region = (slice(*crop.y), slice(*crop.x))
    scan = lambda z: np.clip(np.asarray(image[(crop.z[0] + z, *region)]) / 235.0, 0, 1)

    def overlay(ax, z, lab, title):
        ax.imshow(scan(z), cmap="gray")
        if lab is not None:
            lab = np.asarray(lab[z] if lab.ndim == 3 else lab)
            ax.imshow(np.concatenate([colorize(lab), (lab > 0)[..., None] * 0.55], -1))
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    ground = np.asarray(gt[crop.z[0]:crop.z[1], region[0], region[1]])
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.8))
    here = [c for c in cands if c["z"] == zk]
    point = {c["id"]: c["point"] for c in here}
    links = [(a, b) for a, b, *_ in report["contacts"] if a in point and b in point]
    overlay(axes[0, 0], zk, None, f"Scanner, coupe clé Z={crop.z[0] + zk}")
    overlay(axes[0, 1], zk, separate, f"Prompts SAM2 : {len(here)} boîtes (1 fragment U-Net chacune)")
    for c in here:
        x0, y0, x1, y1 = c["box"]
        axes[0, 1].add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0 + 1, y1 - y0 + 1, fill=False,
                                       ec="yellow", lw=0.7))
    overlay(axes[0, 2], zk, merged, f"Après fusion : {len({c['group'] for c in here})} groupes ; "
            f"liens de contact U-Net en blanc ({len(links)})")
    for a, b in links:
        xs, ys = [point[a][0], point[b][0]], [point[a][1], point[b][1]]
        axes[0, 2].plot(xs, ys, "-", color="white", lw=1.2)
        axes[0, 2].plot(xs, ys, "o", color="red", ms=2)
    overlay(axes[0, 3], zk, ground, f"GT ({len(np.unique(ground[zk])) - 1} os sur cette coupe)")
    overlay(axes[1, 0], zn, ground, f"GT, coupe Z={crop.z[0] + zn} (aucun prompt)")
    panels = [("Référence : U-Net 3D, toutes les coupes", reference, info_ref),
              (f"U-Net P={info['step']} + SAM2, sans fusion", separate, info_sep),
              ("U-Net + SAM2 + fusion (un os = un ID)", merged, info)]
    for ax, (title, lab, meta) in zip(axes[1, 1:], panels):
        if lab is None:
            ax.axis("off")
        else:
            overlay(ax, zn, lab, f"{title}\n{caption(meta)}")
    fig.suptitle(f"{name} — U-Net tous les {info['step']} plans, prompts {info['prompt']}, "
                 "un ID par couleur", fontsize=13)
    fig.tight_layout(h_pad=3.0)
    out = OUT_ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{base}_pipeline.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", choices=list(REGIONS), default="R2")
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--prompt", default="box")
    parser.add_argument("--z-key", type=int, help="coupe clé affichée (Z global, la plus proche)")
    parser.add_argument("--z-other", type=int, help="coupe sans prompt affichée (Z global)")
    args = parser.parse_args(argv)
    print(stride_figure(args.region, f"unet_p{args.step}_{args.prompt}", args.z_key, args.z_other))


if __name__ == "__main__":
    main()


def figure_slice(name, crop, keys) -> int:   # coupe holdout hors coupes clés, la plus centrale
    taken = {crop.z[0] + k for k in keys}
    mid = HOLDOUT[name][len(HOLDOUT[name]) // 2]
    free = [z for z in HOLDOUT[name] if z not in taken] or [z for z in range(*crop.z)
                                                           if z not in taken]
    return min(free or [mid], key=lambda z: abs(z - mid))
