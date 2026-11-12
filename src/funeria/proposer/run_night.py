"""Campagne de nuit : proposeurs (U-Net / détecteur / GT oracle) -> prompts -> SAM2.1, R1-R3.

python -m funeria.proposer.run_night [--regions R2] [--configs unet_box_point ...]
Reprenable : un run dont result.json existe est sauté.
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from ..interactive.engine import load_backend
from ..interactive.volumes import REGIONS, ROOT, load_region
from . import detector, unet
from .common import HOLDOUT, OUT_ROOT, volumes
from .evaluate import evaluate
from .instances import (candidates_from_labels, candidates_from_tracks, link_detections,
                        unet_instances)
from .refine import refine

CONFIGS = {  # nom -> (proposeur, prompt SAM2 ; None = proposeur seul)
    "unet_seul": ("unet", None), "unet_box_point": ("unet", "box_point"),
    "unet_mask": ("unet", "mask"), "det_box": ("det", "box"),
    "det_box_point": ("det", "box_point"), "gt_box_point": ("gt", "box_point"),
}
D_RUNS = ROOT / "runs/zeroshot640/cubes_20261107T225615_227639Z_6b6218"


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, *parts):
        line = time.strftime("%H:%M:%S ") + " ".join(str(p) for p in parts)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


def ensure_models(log, unet_steps, det_steps):
    models = OUT_ROOT / "models"
    if not (models / "unet.json").exists():
        log("Entraînement U-Net", unet_steps, "itérations")
        unet.train(unet_steps)
    if not (models / "detector.json").exists():
        log("Entraînement détecteur", det_steps, "itérations")
        detector.train(det_steps)
    return models


def proposals(name, region, crop, image, models, log):
    """Candidats et (pour le U-Net) instances seules, mis en cache par région."""
    cache = OUT_ROOT / name / "proposals"
    cache.mkdir(parents=True, exist_ok=True)
    holdout = {z - crop.z[0] for z in HOLDOUT[name]}
    out = {}
    if not (cache / "unet_instances.npy").exists():
        model = unet.load(models / "unet.pt")
        prob = unet.predict_region(model, image, crop)
        np.save(cache / "unet_instances.npy", unet_instances(prob))
        np.save(cache / "unet_prob_fg.npy", prob[0].astype(np.float16))
        del model
    inst = np.load(cache / "unet_instances.npy")
    out["unet_labels"] = inst
    out["unet"] = candidates_from_labels(inst, holdout)
    if not (cache / "detections.json").exists():
        model = detector.load(models / "detector.pt")
        dets = detector.detect_region(model, image, crop)
        (cache / "detections.json").write_text(json.dumps(
            [[z, b.tolist(), s] for z, b, s in dets]))
        del model
    dets = [(z, np.array(b, np.float32), s) for z, b, s in
            json.loads((cache / "detections.json").read_text())]
    tracks = link_detections(dets, crop.shape[0])
    out["det"] = candidates_from_tracks(tracks, region.image.astype(np.float32), holdout)
    out["gt"] = candidates_from_labels(region.labels, holdout)
    log(name, "candidats :", {k: len(v) for k, v in out.items() if k != "unet_labels"},
        "détections 2D :", len(dets))
    return out


def run_region(name, configs, backend, models, log):
    crop = REGIONS[name]
    region = load_region("640", crop)
    image, _ = volumes()
    holdout = [z - crop.z[0] for z in HOLDOUT[name]]
    rows = []
    try:
        props = proposals(name, region, crop, image, models, log)
        for cfg in configs:
            folder = OUT_ROOT / name / cfg
            result = folder / "result.json"
            if result.exists():
                rows.append(json.loads(result.read_text()))
                continue
            folder.mkdir(parents=True, exist_ok=True)
            proposer, mode = CONFIGS[cfg]
            t0 = time.time()
            if mode is None:
                pred = props["unet_labels"]
            else:
                cands = props[proposer]
                log(name, cfg, ":", len(cands), "objets")
                pred = refine(backend, region.frames, cands, mode, region.image.shape, log=log)
            np.save(folder / "labels.npy", pred.astype(np.uint16))
            row = {"region": name, "config": cfg, "proposer": proposer, "prompt": mode,
                   "candidates": len(props[proposer]) if mode else int(pred.max()),
                   "seconds": round(time.time() - t0, 1), **evaluate(pred, region.labels, holdout)}
            result.write_text(json.dumps(row, indent=1))
            log(name, cfg, "->", {k: row[k] for k in ("found_large_iou50", "gt_large_objects",
                                                       "pred_objects", "seconds")},
                "Dice", round(row["all_slices"]["dice"], 3))
            rows.append(row)
        d_path = next(D_RUNS.glob(f"*_{name}_D_cubes_z/run/predictions/instances.npy"), None)
        if d_path is not None:
            pred = np.load(d_path)
            rows.append({"region": name, "config": "D_cubes_sam2_seul", "proposer": "sam2_grille",
                         "prompt": "point_grille", "candidates": None, "seconds": None,
                         **evaluate(pred, region.labels, holdout)})
    finally:
        region.close()
    return rows


def write_summary(rows, path: Path):
    flat = []
    for r in rows:
        f = {k: v for k, v in r.items() if not isinstance(v, dict)}
        for scope in ("all_slices", "holdout_slices"):
            f.update({f"{scope}_{k}": v for k, v in r[scope].items()})
        flat.append(f)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", nargs="+", default=["R2", "R3", "R1"])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--unet-steps", type=int, default=12000)
    parser.add_argument("--det-steps", type=int, default=6000)
    args = parser.parse_args(argv)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log = Log(OUT_ROOT / "night.log")
    log("Début", vars(args))
    models = ensure_models(log, args.unet_steps, args.det_steps)
    backend = load_backend(str(ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"),
                           "configs/sam2.1/sam2.1_hiera_b+.yaml")
    rows = []
    try:
        for name in args.regions:
            rows.extend(run_region(name, args.configs, backend, models, log))
            write_summary(rows, OUT_ROOT / "summary.csv")
    finally:
        backend.close()
    try:
        from .figures import region_figure
        for name in args.regions:
            log("Figure :", region_figure(name))
    except Exception as exc:          # une figure ratée ne doit pas masquer les résultats
        log("Figures non générées :", repr(exc))
    log("Terminé :", OUT_ROOT / "summary.csv")


if __name__ == "__main__":
    main()
