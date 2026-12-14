"""U-Net tous les P plans -> prompts SAM2 -> fusion des doublons (un os = un seul ID).

python -m funeria.proposer.run_stride --region R2 --step 8 [--prompt point|box|box_point|mask]
Écrit runs/proposer640/<région>/unet_p<P>_<prompt>/ (fusionné) et .._sans_fusion/ (ablation) :
labels.npy, result.json (métriques GT sur R1-R3) et, pour le fusionné, fusion.json (groupes).
Pour comparer, le U-Net seul sur toutes les coupes (instances 3D, sans SAM2) est évalué de même
dans unet3d_reference/. Dice et décompte des os portent sur toute la région (coupes clés comprises) ;
`python -m funeria.proposer.resultats` en fait un tableau, contre le GT brut et le GT « plein ».
Poids du U-Net (non distribués) : python -m funeria.proposer.unet --steps 12000
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from ..geometry import Crop
from ..interactive.engine import load_backend
from ..interactive.volumes import REGIONS, ROOT, load_region, parse_crop
from . import unet
from .common import OUT_ROOT, REFERENCE, SHAPE, volumes
from .contact import cannot_links, contact_links
from .evaluate import evaluate
from .hierarchy import merge_keys
from .instances import unet_instances
from .run_night import Log
from .split3d import separate
from .stride import fusion_report, key_slices, segment, slice_labels
from .stride_monitor import measured_run

PROMPTS = ("point", "box", "box_point", "mask")
SHOWN = ("found_large_iou50", "gt_large_objects", "pred_objects", "pred_merging_2plus_gt")


def write_run(folder, pred, row, report=None):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "labels.npy", pred.astype(np.uint16 if pred.max() < 65536 else np.uint32))
    (folder / "result.json").write_text(json.dumps(row, indent=1))
    if report is not None:
        (folder / "fusion.json").write_text(json.dumps(report))


def score(row, pred, region, non_key, scored, log) -> dict:
    """Ajoute les métriques GT (régions R1-R3) à `row` et les journalise."""
    if scored:
        row.update(evaluate(pred, region.labels, non_key))
        log(row["region"], row["config"], "->", {k: row[k] for k in SHOWN},
            "Dice", round(row["all_slices"]["dice"], 3))
    else:
        log(row["region"], row["config"], "->", row["pred_ids"], "objets")
    return row


def run_name(args) -> str:
    """Dossier du run : unet_p<P>_<prompt>[_cl<écart>][_<tag>]."""
    tag = getattr(args, "tag", None)
    gap = getattr(args, "cannot_gap", None)
    return (f"unet_p{args.step}_{args.prompt}" + ("" if gap is None else f"_cl{gap:g}")
            + (f"_{tag}" if tag else ""))


def run_region(args, name, crop, backend, log, progress=None) -> list[str]:
    scored = name in REGIONS and not args.no_eval
    region = load_region("640", crop, with_labels=scored)
    try:
        n, reach = crop.shape[0], args.reach or args.step
        keys = key_slices(n, args.step)
        model = unet.load(args.unet, args.device)
        reference = core3d = None
        split, pre_merge = getattr(args, "split", None), getattr(args, "pre_merge", None)
        if scored or split is not None:            # U-Net sur toutes les coupes
            full = unet.predict_region(model, volumes()[0], crop, device=args.device,
                                       batch=args.unet_batch)
            if scored:
                reference = unet_instances(full, args.fg_threshold, args.core_threshold)
            core3d = full[1:] if split is not None else None
            if split is not None and getattr(args, "unet_frontiere", None):   # v8 : 2e U-Net
                f_model = unet.load(args.unet_frontiere, args.device)
                core3d = np.stack([full[1], unet.predict_region(f_model, volumes()[0], crop,
                                                                device=args.device)[2]])
            del full
        t0 = time.time()
        prob = unet.predict_region(model, volumes()[0], crop, device=args.device,
                                   zs=[crop.z[0] + k for k in keys], batch=args.unet_batch)
        del model
        torch.cuda.empty_cache()
        labels = slice_labels(prob, args.fg_threshold, args.core_threshold, args.min_seed,
                              args.min_area)
        if pre_merge is not None:                         # fusion avant séparation (hierarchy)
            labels = merge_keys(labels, prob, pre_merge, relative=True)
        log(name, f"P={args.step} : {len(keys)} coupes clés, instances U-Net par coupe",
            [int(np.unique(lab).size - 1) for lab in labels])
        links = contact_links(labels, prob, args.merge_contact)
        del prob
        log(name, f"{len(links)} paires de fragments voisins fusionnées d'office")
        cannot = () if args.cannot_gap is None else cannot_links(labels, links, args.cannot_gap)
        if cannot:
            log(name, f"{len(cannot)} paires interdites (écart >= {args.cannot_gap} px)")
        base = run_name(args)
        cache = None
        if args.save_tracks:
            (OUT_ROOT / name / base).mkdir(parents=True, exist_ok=True)
            cache = OUT_ROOT / name / base / "tracks.pkl"
        out = segment(backend, region.frames, region.image.shape, labels, keys, args.prompt,
                      reach, args.merge_iou, args.merge_contain, args.group_size, log, links,
                      progress, cannot, cache)
        if split is not None:                            # séparation 3D des objets mélangés
            out["merged"], n_split = separate(out["merged"], core3d, split, *(getattr(
                args, k, None) for k in ("frontiere", "raccord")))
            log(name, f"Séparation 3D : {n_split} objets recoupés")
        if progress is not None:
            progress({"phase": "saving"})
        seconds = round(time.time() - t0, 1)
        non_key = sorted(set(range(n)) - set(keys))
        report = fusion_report(out["candidates"], out["group"], links)
        runs = [(base, out["merged"], report), (base + "_sans_fusion", out["separate"], None)]
        for cfg, pred, rep in runs:
            row = {"region": name, "config": cfg, "proposer": "unet_espace", "prompt": args.prompt,
                   "crop_zyx": [crop.z, crop.y, crop.x], "shape": crop.shape, "key_indices": keys,
                   "step": args.step, "reach": reach, "merge_iou": args.merge_iou,
                   "merge_contain": args.merge_contain, "merge_contact": args.merge_contact,
                   "cannot_gap": args.cannot_gap, "cannot_pairs": len(cannot),
                   "key_slices": len(keys), "candidates": len(out["candidates"]),
                   "pred_ids": int(pred.max()), "seconds": seconds}
            write_run(OUT_ROOT / name / cfg, pred, score(row, pred, region, non_key, scored, log), rep)
        if reference is not None:
            row = {"region": name, "config": REFERENCE, "proposer": "unet_3d_toutes_coupes",
                   "pred_ids": int(reference.max())}
            ref_name = REFERENCE + (f"_{args.tag}" if getattr(args, "tag", None) else "")
            row["config"] = ref_name
            write_run(OUT_ROOT / name / ref_name, reference,
                      score(row, reference, region, non_key, scored, log))
        if scored:
            from .resultats import table
            log("Résultats de la région (tous les essais) :\n" + "\n".join(table(name)))
        if name in REGIONS and not args.no_figure:
            from .figures import region_figure
            from .figures_stride import figure_slice, stride_figure
            z_other = figure_slice(name, crop, keys)
            log("Figure :", region_figure(name, z_other, extra=(REFERENCE, base, base + "_sans_fusion")))
            log("Figure pipeline :", stride_figure(name, base, z_other=z_other))
        return [base, base + "_sans_fusion"]
    finally:
        region.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    region_args = parser.add_mutually_exclusive_group()
    region_args.add_argument("--region", choices=list(REGIONS), help="région prédéfinie (défaut : R2)")
    region_args.add_argument("--crop", help="région libre z0:z1,y0:y1,x0:x1 (grille 640), sans GT")
    region_args.add_argument("--full", action="store_true", help="volume 640³ entier ; bilan R1-R3")
    parser.add_argument("--step", type=int, default=8, help="pas P : le U-Net segmente 1 coupe sur P")
    parser.add_argument("--prompt", choices=PROMPTS, default="box",
                        help="prompt SAM2 posé sur chaque instance U-Net (point : masques géants)")
    parser.add_argument("--reach", type=int, help="coupes propagées autour d'une coupe clé (déf. : P)")
    parser.add_argument("--merge-iou", type=float, default=0.5,
                        help="fusionne deux objets SAM2 dont l'IoU est >= ce seuil (> 1 : désactivé)")
    parser.add_argument("--merge-contain", type=float, default=0.8,
                        help="fusionne si cette part du plus petit est dans l'autre (> 1 : désactivé)")
    parser.add_argument("--merge-contact", type=float, default=0.15, help="fusionne deux fragments "
                        "voisins d'une coupe clé si le cœur sur leur frontière >= seuil (> 1 : non)")
    parser.add_argument("--cannot-gap", type=float, help="interdit de réunir deux instances d'une "
                        "coupe clé sans contact, écartées d'au moins ce nombre de pixels")
    parser.add_argument("--pre-merge", type=float, help="fusion hiérarchique relative des "
                        "instances de chaque coupe clé avant SAM2 (seuil ; absent : aucune)")
    parser.add_argument("--split", type=float, help="séparation 3D des objets après fusion "
                        "(seuil du cœur U-Net, cf. split3d ; absent : aucune)")
    parser.add_argument("--frontiere", type=float, help="séparation 3D aussi par la frontière")
    parser.add_argument("--unet-frontiere", help="U-Net à frontière (--frontiere), sinon --unet")
    parser.add_argument("--raccord", type=float, help="raccord des relais en Z (seuil, raccord.py)")
    parser.add_argument("--save-tracks", action="store_true",
                        help="garde les morceaux SAM2 (tracks.pkl) pour rejouer la fusion (refusion)")
    parser.add_argument("--tag", help="suffixe du dossier de sortie (ex. : nom du U-Net utilisé)")
    parser.add_argument("--unet", default=str(OUT_ROOT / "models" / "unet.pt"))
    parser.add_argument("--fg-threshold", type=float, default=0.5)
    parser.add_argument("--core-threshold", type=float, default=0.4,
                        help="seuil du canal cœur ; plus bas = plus d'os trouvés, plus de fragments")
    # pixels min. d'un cœur, d'une instance ; objets SAM2 par propagation ; plans U-Net à la fois
    for flag, d in (("--min-seed", 10), ("--min-area", 50), ("--group-size", 24), ("--unet-batch", 8)):
        parser.add_argument(flag, type=int, default=d)
    parser.add_argument("--lora", help="matrices LoRA de SAM2 (proposer.sam2_lora, brique 3)")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"))
    parser.add_argument("--model-config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    if min(args.step, args.group_size, args.unet_batch) < 1 or (
            args.reach is not None and args.reach < 1):
        parser.error("step, reach, group-size et unet-batch doivent être >= 1.")
    if args.full:
        name, crop = "FULL640", Crop(*[(0, s) for s in SHAPE])
    elif args.crop:
        name, crop = "crop_" + args.crop.replace(":", "-").replace(",", "_"), parse_crop(args.crop)
    else:
        name = args.region or "R2"
        crop = REGIONS[name]
    crop.validate_in(SHAPE)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log = Log(OUT_ROOT / "stride.log")
    log("Début", vars(args))
    folder = OUT_ROOT / name / run_name(args)
    with measured_run(folder, vars(args)) as progress:
        progress({"phase": "loading"})
        backend = load_backend(args.checkpoint, args.model_config, args.device, args.lora)
        try:
            progress({"phase": "unet"})
            run_region(args, name, crop, backend, log, progress)
        finally:
            backend.close()
        if args.full:
            from .scale_report import write_report
            progress({"phase": "evaluation"})
            log("Bilan 640³ :", write_report(folder, with_gt=not args.no_eval))
        progress({"phase": "completed"})


if __name__ == "__main__":
    main()
