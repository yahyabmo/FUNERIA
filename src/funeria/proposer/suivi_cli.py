"""Brique 5 : lancer le suivi continu sur une région (voir `suivi`).

python -m funeria.proposer.suivi_cli --region R1 --tag s5 --garde 0.7 --fusion 0.2
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
from .merge import combine, compact
from .suivi import track


def main(argv=None):
    import torch
    from ..interactive.engine import load_backend
    from ..interactive.volumes import REGIONS, ROOT, load_region
    from . import unet
    from .common import OUT_ROOT, volumes
    from .evaluate import evaluate, solid_labels
    from .hierarchy import merge_keys
    from .split3d import split_objects
    from .stride import key_slices, slice_labels
    parser = argparse.ArgumentParser(description="Suivi continu des os par SAM2 sur une région.")
    parser.add_argument("--region", choices=["R1", "R2"], required=True)
    parser.add_argument("--tag", default="s1")
    parser.add_argument("--unet", default=str(OUT_ROOT / "models" / "unet_plein.pt"))
    parser.add_argument("--seuil", type=float, default=0.3)
    parser.add_argument("--garde", type=float, default=0.7)
    parser.add_argument("--arret", type=int, default=2)
    parser.add_argument("--split", type=float, default=0.3)
    parser.add_argument("--fusion", type=float, help="IoU de fusion des doublons (absent : aucune)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    crop = REGIONS[args.region]
    region = load_region("640", crop, with_labels=True)
    try:
        t0 = time.time()
        keys = key_slices(crop.shape[0], 8)
        model = unet.load(args.unet, args.device)
        full = unet.predict_region(model, volumes()[0], crop, device=args.device)
        prob = full[:, keys]
        core3d = full[1]
        del model
        torch.cuda.empty_cache()
        labels = merge_keys(slice_labels(prob, 0.5, 0.3), prob, 0.6, relative=True)
        backend = load_backend(str(ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"),
                               "configs/sam2.1/sam2.1_hiera_b+.yaml", args.device)
        try:
            store, stats = track(backend, region.frames, region.image.shape, labels, keys,
                                 seuil=args.seuil, garde=args.garde, arret=args.arret)
        finally:
            backend.close()
        import pickle
        out = OUT_ROOT / args.region / f"suivi_{args.tag}"
        out.mkdir(parents=True, exist_ok=True)
        limits = {o: (min(p), max(p)) for o, p in store.planes.items()}
        with open(out / "tracks.pkl", "wb") as f:
            pickle.dump({"planes": dict(store.planes), "limits": limits, "links": [],
                         "labels_by_key": labels, "keys": keys, "shape": region.image.shape}, f)
        group = {o: o for o in store.planes}
        if args.fusion is not None:                 # fusion des doublons, comme la v7
            from .merge import merge_groups, overlap_stats
            group = merge_groups(limits, overlap_stats(store, limits), args.fusion, None)
        pred = compact(combine(store, group, region.image.shape))[0]
        if args.split:
            pred = split_objects(pred, core3d, args.split)[0]
        solid = solid_labels(region.labels)
        non_key = sorted(set(range(crop.shape[0])) - set(keys))
        ev = evaluate(pred, solid, non_key)
        np.save(out / "labels.npy", pred.astype(np.uint16))
        row = {"region": args.region, "tag": args.tag, "seuil": args.seuil, "garde": args.garde,
               "arret": args.arret, "split": args.split, "key_indices": keys, **stats,
               "found_large_iou50": ev["found_large_iou50"],
               "gt_large_split_2plus": ev["gt_large_split_2plus"],
               "pred_merging_2plus_gt": ev["pred_merging_2plus_gt"],
               "pred_objects": ev["pred_objects"], "seconds": round(time.time() - t0, 1)}
        (out / "result.json").write_text(json.dumps(row, indent=1))
        print(json.dumps(row), flush=True)
    finally:
        region.close()


if __name__ == "__main__":
    main()
