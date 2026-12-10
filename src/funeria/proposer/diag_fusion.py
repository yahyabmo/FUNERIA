"""Diagnostic de la fusion, avant de la modifier : borne oracle et validité des interdictions.

python -m funeria.proposer.diag_fusion --region R2 [--step 8]

1. Borne oracle : les morceaux SAM2 non fusionnés (run `unet_p<P>_box_sans_fusion`) sont
   recollés selon l'os GT où tombe la majorité de leurs voxels. C'est le meilleur score qu'une
   fusion, quelle qu'elle soit, peut atteindre avec ces morceaux.
2. Interdictions : sur chaque coupe clé, chaque paire d'instances U-Net est classée (liée d'office
   par le contact, voisine non liée, éloignée) puis comparée au GT (même os ou non). Une règle
   « deux instances d'une même coupe sont deux os » se trompe sur les paires « même os ».
"""
from __future__ import annotations
import argparse
from scipy import ndimage
import json
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from . import unet
from .common import OUT_ROOT, volumes
from .contact import MIN_CONTACT, contact_links, contacts
from .evaluate import evaluate
from .merge import compact
from .stride import key_slices, slice_labels

SHOWN = ("found_large_iou50", "gt_large_objects", "pred_objects", "pred_merging_2plus_gt")


def majority(pred: np.ndarray, gt: np.ndarray, min_share: float = 0.5) -> dict[int, int]:
    """{objet prédit: os GT} quand au moins `min_share` des voxels de l'objet tombent dans cet os."""
    sel = pred > 0
    p, g = pred[sel].astype(np.int64), gt[sel].astype(np.int64)
    size = np.bincount(p)
    pairs, count = np.unique(p * 65536 + g, return_counts=True)
    out = {}
    for key, n in zip(pairs, count):
        pid, gid = int(key // 65536), int(key % 65536)
        if gid and n >= min_share * size[pid]:
            out[pid] = gid
    return out


def oracle_merge(pieces: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Recolle les morceaux par os GT majoritaire ; les autres restent seuls."""
    lut = np.arange(int(pieces.max()) + 1, dtype=np.int64)
    offset = int(lut[-1]) + 1
    for pid, gid in majority(pieces, gt).items():
        lut[pid] = offset + gid
    return compact(lut[pieces].astype(np.uint32))[0]


def pair_census(labels_by_key, gt_by_key, prob, threshold: float) -> dict:
    """Paires d'instances d'une même coupe clé, par type (lié, voisin, éloigné) et vérité GT."""
    linked = {(a, b) for a, b, _ in contact_links(labels_by_key, prob, threshold)}
    census = {f"{kind}_{truth}": 0 for kind in ("lie", "voisin", "eloigne")
              for truth in ("meme_os", "os_differents", "inconnu")}
    gaps = {"meme_os": [], "os_differents": []}     # écart en pixels des paires éloignées
    for k, (labels, gt) in enumerate(zip(labels_by_key, gt_by_key)):
        owner = majority(labels, gt)
        touching = {pair for pair, (n, _) in contacts(labels, prob[1, k]).items() if n >= MIN_CONTACT}
        ids = [int(i) for i in np.unique(labels) if i]
        dist = {a: ndimage.distance_transform_edt(labels != a) for a in ids}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                kind = "lie" if (a, b) in linked else "voisin" if (a, b) in touching else "eloigne"
                if a not in owner or b not in owner:
                    truth = "inconnu"
                else:
                    truth = "meme_os" if owner[a] == owner[b] else "os_differents"
                census[f"{kind}_{truth}"] += 1
                if kind == "eloigne" and truth in gaps:
                    gaps[truth].append(float(dist[a][labels == b].min()))
    edges = [0, 3, 6, 10, 20, 40, 1e9]
    for truth, values in gaps.items():
        hist = np.histogram(values, edges)[0]
        census["ecart_" + truth] = {f"<{e}" if e < 1e9 else ">=40": int(h)
                                    for e, h in zip(edges[1:], hist)}
    return census


def piece_owner(store, gt: np.ndarray, min_share: float = 0.5) -> dict[int, int]:
    """{morceau SAM2: os GT} quand au moins `min_share` de ses voxels tombent dans cet os."""
    owner = {}
    for oid, planes in store.planes.items():
        values = np.concatenate([gt[z, y0:y0 + c.shape[0], x0:x0 + c.shape[1]][c > 0]
                                 for z, (y0, x0, c) in planes.items()])
        counts = np.bincount(values.astype(np.int64))
        if len(counts) > 1:
            g = int(counts[1:].argmax()) + 1
            if counts[g] >= min_share * len(values):
                owner[oid] = g
    return owner


def edge_audit(store, data, gt, iou=0.5, contain=0.8, gap=None) -> dict:
    """Unions faites par la fusion, par type, jugées contre le GT (justes, fausses, inconnues)."""
    from .contact import cannot_links
    from .merge import merge_groups, overlap_stats
    owner = piece_owner(store, gt)
    cannot = set() if gap is None else cannot_links(data["labels_by_key"], data["links"], gap)
    report = {"edges": []}
    merge_groups(data["limits"], overlap_stats(store, data["limits"]), iou, contain,
                 data["links"], cannot, report)
    audit = {}
    for kind, a, b in report["edges"]:
        verdict = ("inconnue" if a not in owner or b not in owner
                   else "juste" if owner[a] == owner[b] else "fausse")
        audit.setdefault(kind, {"juste": 0, "fausse": 0, "inconnue": 0})[verdict] += 1
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", choices=list(REGIONS), default="R2")
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--unet", default=str(OUT_ROOT / "models" / "unet.pt"))
    parser.add_argument("--fg-threshold", type=float, default=0.5)
    parser.add_argument("--core-threshold", type=float, default=0.4)
    parser.add_argument("--min-seed", type=int, default=10)
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--merge-contact", type=float, default=0.15)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    crop = REGIONS[args.region]
    region = load_region("640", crop, with_labels=True)
    try:
        gt = region.labels
        n = crop.shape[0]
        keys = key_slices(n, args.step)
        non_key = sorted(set(range(n)) - set(keys))
        out = {"region": args.region, "step": args.step}

        base = OUT_ROOT / args.region / f"unet_p{args.step}_box"
        pieces_path = base.parent / (base.name + "_sans_fusion") / "labels.npy"
        if pieces_path.exists():
            pieces = np.load(pieces_path).astype(np.uint32)
            merged = np.load(base / "labels.npy").astype(np.uint32)
            for name, pred in (("fusion_actuelle", merged), ("sans_fusion", pieces),
                               ("fusion_oracle", oracle_merge(pieces, gt))):
                row = evaluate(pred, gt, non_key)
                out[name] = {k: row[k] for k in SHOWN} | {"dice": round(row["all_slices"]["dice"], 3)}
                print(name, out[name], flush=True)
        else:
            print("Pas de run", pieces_path, ": lancer run_stride d'abord.", flush=True)

        model = unet.load(args.unet, args.device)
        prob = unet.predict_region(model, volumes()[0], crop, device=args.device,
                                   zs=[crop.z[0] + k for k in keys])
        labels = slice_labels(prob, args.fg_threshold, args.core_threshold, args.min_seed,
                              args.min_area)
        out["paires_meme_coupe"] = pair_census(labels, [gt[k] for k in keys], prob,
                                               args.merge_contact)
        print("paires", out["paires_meme_coupe"], flush=True)

        tracks = base / "tracks.pkl"
        if tracks.exists():
            from .refusion import load_tracks
            store, data = load_tracks(tracks)
            for gap in (None, 20.0):
                audit = edge_audit(store, data, gt, gap=gap)
                out[f"unions_ecart_{gap}"] = audit
                print("unions, écart interdit", gap, audit, flush=True)
        path = OUT_ROOT / args.region / f"diag_fusion_p{args.step}.json"
        path.write_text(json.dumps(out, indent=1))
        print("Écrit", path)
    finally:
        region.close()


if __name__ == "__main__":
    main()
