"""Fusion 3D après SAM2 par l'intensité du scanner au contact (brique 4, 12/12).

python -m funeria.proposer.diag_contact3d --run unet_p8_box_cl20_r34_plein

Le cœur du U-Net ne sépare pas un contact entre deux os d'une coupure dans un même os
(`hierarchy`). Autre signal : l'image elle-même. Deux objets SAM2 qui découpent un même os
se touchent dans de la matière osseuse (interface claire) ; deux os distincts se touchent
souvent à travers un mince espace (interface plus sombre que leur intérieur).

1. Rejoue la fusion retenue sur les morceaux SAM2 gardés (tracks.pkl).
2. Pour chaque paire d'objets finals qui se touchent en 3D (6-connexité) : surface de contact,
   intensité moyenne de l'interface, et rapport à l'intensité moyenne du plus sombre des deux.
   Vérité : même os GT plein majoritaire ou non. Séparabilité mesurée par l'AUC.
3. Fusionne les paires au-dessus d'un seuil et compte os trouvés, coupés, mélangés.
R3 refusée.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .common import OUT_ROOT
from .contact import cannot_links
from .diag_fusion import majority
from .evaluate import evaluate, solid_labels
from .merge import combine, compact, merge_groups, overlap_stats
from .refusion import load_tracks


def interfaces(pred: np.ndarray, image: np.ndarray) -> dict:
    """{(a, b): (voxels de contact, somme d'intensité)} sur les 3 axes, a < b."""
    out = {}
    img = image.astype(np.float64)
    for axis in range(3):
        n = pred.shape[axis]
        a, b = (np.take(pred, range(0, n - 1), axis), np.take(pred, range(1, n), axis))
        ia, ib = np.take(img, range(0, n - 1), axis), np.take(img, range(1, n), axis)
        sel = (a != b) & (a > 0) & (b > 0)
        lo = np.minimum(a[sel], b[sel]).astype(np.int64)
        hi = np.maximum(a[sel], b[sel]).astype(np.int64)
        keys, inv = np.unique(lo << 32 | hi, return_inverse=True)
        cnt, tot = np.bincount(inv), np.bincount(inv, weights=(ia[sel] + ib[sel]) / 2)
        for k, c, t in zip(keys, cnt, tot):
            pair = (int(k >> 32), int(k & 0xFFFFFFFF))
            c0, t0 = out.get(pair, (0, 0.0))
            out[pair] = (c0 + int(c), t0 + float(t))
    return out


def auc(score, truth) -> float:
    score, truth = np.asarray(score, float), np.asarray(truth, bool)
    pos, neg = score[truth], score[~truth]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def merge_pairs(pred: np.ndarray, pairs) -> np.ndarray:
    parent = list(range(int(pred.max()) + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(b)] = find(a)
    lut = np.array([find(i) for i in range(len(parent))], np.uint32)
    return lut[pred]


def oracle_split(pred, solid, non_key, name) -> dict:
    """Plafond de la séparation : chaque objet mélangé est recoupé selon le GT plein."""
    ev = evaluate(pred, solid, non_key)
    sel = (pred > 0) & (solid > 0)
    pairs, inter = np.unique(pred[sel].astype(np.int64) * 65536 + solid[sel], return_counts=True)
    g_size = np.bincount(solid.ravel())
    hits = {}
    for key, n in zip(pairs, inter):
        if n >= 0.2 * g_size[key % 65536]:
            hits.setdefault(int(key // 65536), []).append(int(key % 65536))
    mixed = [p for p, gs in hits.items() if len(gs) >= 2]
    out, top = pred.astype(np.int64).copy(), int(pred.max())
    for p in mixed:
        part = (pred == p) & (solid > 0)
        out[part] = top + solid[part]
        top += int(solid.max()) + 1
    out = compact(out.astype(np.uint32))[0]
    ev2 = evaluate(out, solid, non_key)
    row = {"region": name, "ratio": "oracle_separation", "objets_melanges": len(mixed),
           "found": ev2["found_large_iou50"], "large": ev2["gt_large_objects"],
           "split": ev2["gt_large_split_2plus"], "merging": ev2["pred_merging_2plus_gt"],
           "objects": ev2["pred_objects"], "found_avant": ev["found_large_iou50"]}
    print(json.dumps(row), flush=True)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="unet_p8_box_cl20_r34_plein")
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=["R1", "R2"])
    parser.add_argument("--gap", type=float, default=10, help="fusion rejouée : écart interdit")
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--contain", type=float, help="absent : inclusion désactivée")
    parser.add_argument("--min-contact", type=int, default=50, help="voxels de contact minimum")
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.8, 0.9, 1.0, 1.1, 1.2])
    parser.add_argument("--out", default="diag_contact3d")
    args = parser.parse_args(argv)
    rows, pairs_out = [], []
    for name in args.regions:
        store, data = load_tracks(OUT_ROOT / name / args.run / "tracks.pkl")
        region = load_region("640", REGIONS[name], with_labels=True)
        image, gt = region.image, region.labels
        region.close()
        solid = solid_labels(gt)
        keys = data["keys"]
        non_key = sorted(set(range(gt.shape[0])) - set(keys))
        cannot = cannot_links(data["labels_by_key"], data["links"], args.gap)
        group = merge_groups(data["limits"], overlap_stats(store, data["limits"]), args.iou,
                             args.contain, data["links"], cannot)
        pred = compact(combine(store, group, data["shape"]))[0]
        owner = majority(pred, solid)
        flat = pred.ravel().astype(np.int64)
        mean_in = np.bincount(flat, weights=image.ravel().astype(np.float64)) / np.maximum(
            np.bincount(flat), 1)
        stats = []
        for (a, b), (n, total) in interfaces(pred, image).items():
            if n < args.min_contact:
                continue
            level = total / n
            stats.append({"region": name, "a": a, "b": b, "contact": n, "interface": level,
                          "ratio": level / max(min(mean_in[a], mean_in[b]), 1e-6),
                          "same": a in owner and owner.get(a) == owner.get(b)})
        pairs_out += stats
        truth = [s["same"] for s in stats]
        print(name, f"{len(stats)} paires en contact, {sum(truth)} sur un même os ; AUC",
              {k: round(auc([s[k] for s in stats], truth), 3) for k in ("interface", "ratio", "contact")},
              flush=True)
        base = evaluate(pred, solid, non_key)
        for r in [None, "oracle"] + args.ratios:
            if r == "oracle":                       # plafond : seules les paires d'un même os
                chosen = [(s["a"], s["b"]) for s in stats if s["same"]]
            else:
                chosen = [] if r is None else [(s["a"], s["b"]) for s in stats if s["ratio"] >= r]
            merged = merge_pairs(pred, chosen) if chosen else pred
            if r == "oracle":
                rows.append(oracle_split(pred, solid, non_key, name))
            ev = base if r is None else evaluate(merged, solid, non_key)
            row = {"region": name, "ratio": r, "unions": len(chosen),
                   "vraies_unions": sum(s["same"] for s in stats if r is not None and (
                       r == "oracle" or s["ratio"] >= r)),
                   "found": ev["found_large_iou50"], "large": ev["gt_large_objects"],
                   "split": ev["gt_large_split_2plus"], "merging": ev["pred_merging_2plus_gt"],
                   "objects": ev["pred_objects"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = OUT_ROOT / (args.out + ".json")
    out.write_text(json.dumps({"rows": rows, "pairs": pairs_out}, indent=1, default=float))
    print("Écrit :", out)


if __name__ == "__main__":
    main()
