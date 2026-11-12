"""Evaluer un run cubes contre un TIFF de labels GT 3D (diagnostic, pas une validation anatomique).

Pour chaque ID predit : label GT le plus recouvrant, Dice/precision/rappel volumiques,
et Dice hors du plan de support GT (oracle) quand le run en a utilise un.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .geometry import Crop
from .io.json_utils import read_document, write_json
from .io.manifest import volume_spec
from .io.tiff import TiffVolume
from .metrics import confusion


def evaluate(run: Path, gt_path: str) -> dict:
    meta = read_document(run / "predictions" / "metadata.json")
    region = Crop(**{axis: tuple(meta["crop_bounds"][axis]) for axis in "zyx"})
    instances = np.load(run / "predictions" / "instances.npy")
    spec = volume_spec({"path": gt_path, "axes": "ZYX", "shape_zyx": meta["source_shape_zyx"]}, Path.cwd())
    with TiffVolume(spec) as reader:
        gt = np.stack([reader.plane(z, region) for z in range(*region.z)])
    if gt.shape != instances.shape:
        raise ValueError("Grilles GT/prediction incompatibles.")
    support = run / "gt_support.json"
    support_z = read_document(support)["z"] - region.z[0] if support.exists() else None
    off_support = np.ones(gt.shape, bool)
    if support_z is not None:
        off_support[support_z] = False
    rows = []
    for oid in (int(value) for value in np.unique(instances) if value):
        pred = instances == oid
        labels, counts = np.unique(gt[pred], return_counts=True)
        overlap = {int(label): int(count) for label, count in zip(labels, counts) if label}
        best = max(overlap, key=overlap.get) if overlap else None
        target = gt == best if best is not None else np.zeros_like(pred)
        rows.append({"object_id": oid, "voxels": int(pred.sum()), "best_gt_label": best,
                     "voxels_on_unlabeled_gt": int((pred & (gt == 0)).sum()),
                     "gt_labels_touched": overlap,
                     "all": confusion(pred, target).scores(),
                     "off_support": confusion(pred, target, off_support).scores(),
                     "dice_per_z": [round(confusion(pred[z], target[z]).scores()["dice"], 4)
                                    for z in range(len(pred))]})
    present = {int(label): int((gt == label).sum()) for label in np.unique(gt) if label}
    matched = {row["best_gt_label"] for row in rows}
    return {"run": str(run), "gt": gt_path, "crop_bounds": meta["crop_bounds"], "support_z_local": support_z,
            "objects": rows, "gt_labels_in_crop": present,
            "gt_labels_without_prediction": sorted(set(present) - matched),
            "note": "Diagnostic GT : plan de support exclu de off_support ; une GT incomplete "
                    "compte les os non annotes comme faux positifs."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gt", required=True, help="TIFF de labels GT 3D (ZYX), meme grille que l'image.")
    args = parser.parse_args()
    result = evaluate(args.run, args.gt)
    write_json(args.run / "gt_evaluation.json", result)
    for row in result["objects"]:
        print(f"ID {row['object_id']} -> GT {row['best_gt_label']} : Dice {row['all']['dice']:.3f}, "
              f"hors support {row['off_support']['dice']:.3f}, precision {row['all']['precision']:.3f}, "
              f"rappel {row['all']['recall']:.3f}, voxels sans label GT {row['voxels_on_unlabeled_gt']}")
    print(f"Labels GT sans prediction : {result['gt_labels_without_prediction']}")
    print(f"Ecrit : {args.run / 'gt_evaluation.json'}")


if __name__ == "__main__":
    main()
