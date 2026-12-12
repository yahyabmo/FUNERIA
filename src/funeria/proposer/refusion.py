"""Refusion hors ligne : rejoue la fusion sur les morceaux SAM2 gardés, sans relancer SAM2.

python -m funeria.proposer.run_stride --region R2 --save-tracks      (une fois par région)
python -m funeria.proposer.refusion --regions R1 R2 --gaps none 0 20 40 --ious 0.3 0.5

Chaque combinaison (écart minimal des paires interdites, seuil IoU, seuil d'inclusion) est
évaluée contre le GT de chaque région. R3 est réservée au chiffre final : la refuser ici
sauf demande explicite (--allow-r3).
"""
from __future__ import annotations
import argparse
import itertools
import json
import pickle
import time
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .common import OUT_ROOT
from .contact import cannot_links
from .evaluate import evaluate, solid_labels
from .merge import TrackStore, combine, compact, merge_groups, overlap_stats


def load_tracks(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    store = TrackStore(data["shape"])
    store.planes.update(data["planes"])
    return store, data


def parse_gap(text: str):
    return None if text == "none" else float(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=list(REGIONS))
    parser.add_argument("--run", default="unet_p8_box", help="dossier du run qui a gardé tracks.pkl")
    parser.add_argument("--gaps", nargs="+", default=["none", "0", "10", "20", "40"])
    parser.add_argument("--ious", nargs="+", type=float, default=[0.3, 0.4, 0.5])
    parser.add_argument("--contains", nargs="+", type=float, default=[0.6, 0.8, 1.1],
                        help="> 1 : inclusion désactivée")
    parser.add_argument("--allow-r3", action="store_true")
    parser.add_argument("--out", default="refusion")
    args = parser.parse_args(argv)
    if "R3" in args.regions and not args.allow_r3:
        parser.error("R3 est réservée au chiffre final (--allow-r3 pour l'utiliser).")

    rows = []
    for name in args.regions:
        store, data = load_tracks(OUT_ROOT / name / args.run / "tracks.pkl")
        limits, links, keys = data["limits"], data["links"], data["keys"]
        region = load_region("640", REGIONS[name], with_labels=True)
        gt = region.labels
        region.close()
        solid = solid_labels(gt)
        non_key = sorted(set(range(gt.shape[0])) - set(keys))
        stats = overlap_stats(store, limits)
        cannot_by_gap = {g: (set() if g is None else cannot_links(data["labels_by_key"], links, g))
                         for g in map(parse_gap, args.gaps)}
        for gap, iou, contain in itertools.product(cannot_by_gap, args.ious, args.contains):
            t0, report = time.time(), {}
            group = merge_groups(limits, stats, iou, contain if contain <= 1 else None, links,
                                 cannot_by_gap[gap], report)
            pred = compact(combine(store, group, data["shape"]))[0]
            raw, full = evaluate(pred, gt, non_key), evaluate(pred, solid, non_key)
            row = {"region": name, "gap": gap, "iou": iou, "contain": contain,
                   "found": raw["found_large_iou50"], "large": raw["gt_large_objects"],
                   "found_solid": full["found_large_iou50"], "large_solid": full["gt_large_objects"],
                   "objects": raw["pred_objects"], "merging_2plus": raw["pred_merging_2plus_gt"],
                   "split_solid": full["gt_large_split_2plus"],
                   "dice": round(raw["all_slices"]["dice"], 3), "cannot_pairs": len(cannot_by_gap[gap]),
                   **report, "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    out = OUT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    by_cfg = {}
    for r in rows:
        by_cfg.setdefault((r["gap"], r["iou"], r["contain"]), []).append(r)
    lines = ["| écart interdit | IoU | inclusion | " + " | ".join(
        f"{n} os | {n} os plein | {n} objets | {n} mélanges" for n in args.regions) + " | total os |",
             "|" + " --- |" * (4 + 4 * len(args.regions))]
    ranked = sorted(by_cfg.items(), key=lambda kv: -sum(r["found"] for r in kv[1]))
    for (gap, iou, contain), rs in ranked:
        cells = " | ".join(f"{r['found']}/{r['large']} | {r['found_solid']}/{r['large_solid']} | "
                           f"{r['objects']} | {r['merging_2plus']}" for r in rs)
        lines.append(f"| {'aucun' if gap is None else f'{gap:g}'} | {iou} | "
                     f"{'non' if contain > 1 else contain} | {cells} | {sum(r['found'] for r in rs)} |")
    (out / "tableau.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
