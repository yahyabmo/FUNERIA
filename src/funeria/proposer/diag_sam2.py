"""Diagnostic de SAM2 avant de l'adapter (option D) : où se perdent les os ?

python -m funeria.proposer.diag_sam2 --region R2 [--run unet_p8_box_cl20_r34_none] [--gt-prompts]

1. Entonnoir (sans GPU, depuis tracks.pkl) : chaque os GT d'au moins 1000 voxels reçoit l'étape
   où il est perdu :
   - sans_prompt : aucune instance U-Net d'une coupe clé ne tombe en majorité sur lui ;
   - sam2        : il a un prompt, mais même une fusion parfaite des morceaux SAM2 n'atteint
                   pas IoU 0,5 (masques SAM2 trop mauvais) ;
   - fusion      : la fusion parfaite le retrouve, la fusion réelle non ;
   - trouve.
   Pour comparaison : retrouvé ou non par le U-Net seul (instances 3D sur toutes les coupes).
   Les mêmes comptes sont faits contre le GT « plein » (os trabéculaires bouchés), car SAM2 rend
   des masques pleins alors que le GT est ajouré.
2. --gt-prompts (GPU) : SAM2 reçoit des boîtes parfaites (os GT des coupes clés) puis les morceaux
   sont recollés parfaitement. C'est le plafond de SAM2 tel quel : si ce plafond est bas, c'est
   SAM2 qu'il faut adapter ; s'il est haut, ce sont les prompts du U-Net.
Écrit runs/proposer640/<R>/diag_sam2.json. R3 refusée (chiffre final).
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from ..interactive.volumes import REGIONS, ROOT, load_region
from .common import OUT_ROOT
from .contact import cannot_links
from .diag_fusion import majority, oracle_merge
from .evaluate import LARGE, overlaps, solid_labels
from .merge import combine, compact, merge_groups, overlap_stats
from .refusion import load_tracks

FUSION = (20.0, 0.5, 0.6)


def best_iou(pred: np.ndarray, gt: np.ndarray) -> dict[int, float]:
    """{os GT: meilleure IoU avec un objet prédit}."""
    _, g_ids, _, iou, _, g_size = overlaps(pred, gt)
    best = {int(g): 0.0 for g in g_size}
    for g, v in zip(g_ids, iou):
        best[int(g)] = max(best[int(g)], float(v))
    return best


def fused(store, data):
    gap, iou, contain = FUSION
    cannot = cannot_links(data["labels_by_key"], data["links"], gap)
    group = merge_groups(data["limits"], overlap_stats(store, data["limits"]), iou, contain,
                         data["links"], cannot)
    return compact(combine(store, group, data["shape"]))[0]


def funnel(gt, keys, labels_by_key, pieces, pred, unet3d) -> dict:
    """Étape de perte de chaque gros os GT (voir docstring)."""
    sizes = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    large = sorted(int(g) for g, s in sizes.items() if s >= LARGE)
    prompted = set()
    for lab, z in zip(labels_by_key, keys):
        prompted |= set(majority(lab, gt[z]).values())
    oracle = best_iou(oracle_merge(pieces, gt), gt)
    real = best_iou(pred, gt)
    alone = best_iou(unet3d, gt) if unet3d is not None else {}
    stages = {}
    for g in large:
        if real.get(g, 0) >= 0.5:
            stages[g] = "trouve"
        elif oracle.get(g, 0) >= 0.5:
            stages[g] = "fusion"
        elif g in prompted:
            stages[g] = "sam2"
        else:
            stages[g] = "sans_prompt"
    count = {k: sum(v == k for v in stages.values()) for k in ("trouve", "fusion", "sam2", "sans_prompt")}
    unet_found = {g for g in large if alone.get(g, 0) >= 0.5}
    count["gros_os"] = len(large)
    count["unet3d_trouve"] = len(unet_found)
    count["unet3d_trouve_mais_perdu"] = {k: sum(stages[g] == k for g in unet_found)
                                        for k in ("fusion", "sam2", "sans_prompt")}
    count["iou_oracle_mediane_os_sam2"] = float(np.median(
        [oracle.get(g, 0) for g in large if stages[g] == "sam2"] or [np.nan]))
    count["taille_mediane"] = {k: float(np.median([sizes[g] for g in large if stages[g] == k]
                                                  or [np.nan])) for k in ("trouve", "sam2", "sans_prompt")}
    return count


def gt_prompt_ceiling(region, gt, keys, reach, device, log=print, lora=None) -> dict:
    """SAM2 avec boîtes GT parfaites sur les coupes clés + recollage parfait."""
    from ..interactive.engine import load_backend
    from .stride import segment
    labels_by_key, offset = [], 0
    for z in keys:
        plane = compact(gt[z].astype(np.uint32))[0].astype(np.int64)
        plane[plane > 0] += offset
        offset = max(offset, int(plane.max()))
        labels_by_key.append(plane)
    backend = load_backend(str(ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"),
                           "configs/sam2.1/sam2.1_hiera_b+.yaml", device, lora)
    try:
        out = segment(backend, region.frames, gt.shape, labels_by_key, keys, "box", reach,
                      2.0, None, 24, log)
    finally:
        backend.close()
    pieces = out["separate"]
    result = {}
    for name, ref in (("gt", gt), ("gt_plein", solid_labels(gt))):
        best = best_iou(oracle_merge(pieces, ref), ref)
        sizes = dict(zip(*np.unique(ref[ref > 0], return_counts=True)))
        large = [g for g, s in sizes.items() if s >= LARGE]
        result[name] = {"trouve": sum(best.get(int(g), 0) >= 0.5 for g in large),
                        "gros_os": len(large),
                        "iou_mediane": float(np.median([best.get(int(g), 0) for g in large]))}
    return result


def main(argv=None):
    from .stride import key_slices
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", default="R2", choices=["R1", "R2"])
    parser.add_argument("--run", default="unet_p8_box_cl20_r34_none")
    parser.add_argument("--reference", default="unet3d_reference_r34_none")
    parser.add_argument("--gt-prompts", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lora", help="matrices LoRA de SAM2 (brique 3) pour le plafond")
    args = parser.parse_args(argv)

    store, data = load_tracks(OUT_ROOT / args.region / args.run / "tracks.pkl")
    region = load_region("640", REGIONS[args.region], with_labels=True)
    gt = region.labels
    keys = data["keys"]
    pieces = compact(combine(store, {o: o for o in data["limits"]}, data["shape"]))[0]
    pred = fused(store, data)
    ref_path = OUT_ROOT / args.region / args.reference / "labels.npy"
    unet3d = np.load(ref_path) if ref_path.exists() else None
    report = {"region": args.region, "run": args.run}
    report["entonnoir_gt"] = funnel(gt, keys, data["labels_by_key"], pieces, pred, unet3d)
    print("Entonnoir (GT brut) :", json.dumps(report["entonnoir_gt"]), flush=True)
    solid = solid_labels(gt)
    report["entonnoir_gt_plein"] = funnel(solid, keys, data["labels_by_key"], pieces, pred, unet3d)
    print("Entonnoir (GT plein) :", json.dumps(report["entonnoir_gt_plein"]), flush=True)
    if args.gt_prompts:
        report["plafond_sam2_prompts_gt"] = gt_prompt_ceiling(
            region, gt, keys, 8, args.device, lora=args.lora)
        print("Plafond SAM2 avec prompts GT :", report["plafond_sam2_prompts_gt"], flush=True)
    region.close()
    path = OUT_ROOT / args.region / ("diag_sam2" + ("_lora" if args.lora else "") + ".json")
    path.write_text(json.dumps(report, indent=1))
    print("Écrit :", path)


if __name__ == "__main__":
    main()
