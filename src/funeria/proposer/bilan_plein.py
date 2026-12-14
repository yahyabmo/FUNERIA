"""Bilan de runs du pipeline contre le GT plein, R1 + R2 (os trouvés, coupés, mélangés).

python -m funeria.proposer.bilan_plein unet_p8_box_cl10_brique4 unet_p8_box_cl10_b2_imagenet

Chaque nom est un dossier runs/proposer640/<région>/<nom>/ écrit par run_stride (labels.npy,
result.json). Os comptés en 3D sur toute la région (coupes clés comprises), comme dans run_stride. R3 refusée.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from ..interactive.volumes import REGIONS, load_region
from .common import OUT_ROOT
from .evaluate import evaluate, solid_labels


def score_run(run: str, solids: dict) -> dict:
    """{région: (trouvés, gros os, coupés, mélangés, Dice)} pour un dossier de run."""
    out = {}
    for name, solid in solids.items():
        folder = OUT_ROOT / name / run
        if (folder / "labels.npy").exists():
            keys = json.loads((folder / "result.json").read_text())["key_indices"]
            non_key = sorted(set(range(solid.shape[0])) - set(keys))
            ev = evaluate(np.load(folder / "labels.npy"), solid, non_key)
            out[name] = (ev["found_large_iou50"], ev["gt_large_objects"], ev["gt_large_split_2plus"],
                         ev["pred_merging_2plus_gt"], ev["all_slices"]["dice"])
    return out


def load_solids(regions) -> dict:
    solids = {}
    for name in regions:
        region = load_region("640", REGIONS[name], with_labels=True)
        solids[name] = solid_labels(region.labels)
        region.close()
    return solids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--regions", nargs="+", default=["R1", "R2"], choices=["R1", "R2"])
    args = parser.parse_args(argv)
    solids = load_solids(args.regions)
    lines = ["| run | os trouvés /134 | R1 | R2 | os coupés | objets mélangés | Dice plein |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for run in args.runs:
        res = score_run(run, solids)
        per = [f"{res[n][0]}/{res[n][1]}" if n in res else "-" for n in solids]
        tot = [sum(v[k] for v in res.values()) for k in (0, 2, 3)]
        dice = np.mean([v[4] for v in res.values()]) if res else float("nan")
        lines.append(f"| {run} | {tot[0]} | {' | '.join(per)} | {tot[1]} | {tot[2]} | {dice:.3f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
