"""Évaluation par identités explicitement déclarées, distincte des décisions d'inférence."""
from contextlib import ExitStack
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..io.json_utils import read_document, write_json
from ..io.manifest import volume_spec
from ..io.tiff import TiffVolume
from ..labels import LabelSchema
from ..metrics import confusion
from .diagnostics import write_rows
from .surface import assd


def evaluate_instances(episode, predictions, output, cfg):
    if not cfg["persistent_instances"] or episode.annotation is None:
        result = {"status": "not_evaluated", "reason": "persistent_instances_not_declared_or_no_annotation"}
        write_json(output / "instance_metrics.json", result)
        return result
    ann = episode.annotation
    schema = LabelSchema.from_dict(ann["labels"])
    meta = read_document(predictions / "metadata.json")
    ids, gt_ids = meta["object_ids"], list(schema.foreground)
    gt_index = {value: j for j, value in enumerate(gt_ids)}
    mapping = {int(k): v for k, v in ann.get("object_labels", {}).items()}
    if any(i not in mapping or len(mapping[i]) != 1 or mapping[i][0] not in gt_ids for i in ids):
        raise ValueError("Métriques d'identité : une correspondance GT unique par objet est requise.")
    masks = np.load(predictions / "object_masks.npy", mmap_mode="r", allow_pickle=False)
    depth = episode.crop.shape[0]
    pred_areas = np.zeros((len(ids), depth), np.int64)
    gt_areas = np.zeros((len(gt_ids), depth), np.int64)
    intersections = np.zeros((len(ids), len(gt_ids)), np.int64)
    known = np.zeros(depth, bool)
    dominant = np.full((len(ids), depth), -1, int)
    ambiguous = np.zeros(len(ids), int)
    multi_gt_overlap = np.zeros(len(ids), int)
    fragmented_gt = np.zeros(len(gt_ids), int)
    rows, objects = [], []
    try:
        with ExitStack() as stack:
            reader = stack.enter_context(TiffVolume(volume_spec(ann, episode.manifest_path.parent)))
            validity = stack.enter_context(TiffVolume(volume_spec(
                ann["validity"], episode.manifest_path.parent))) if ann.get("validity") else None
            for local in range(depth):
                z = episode.crop.z[0] + local
                raw = reader.plane(z, episode.crop)
                valid = validity.plane(z, episode.crop) if validity else None
                if valid is not None and not np.isin(valid, [0, 1]).all():
                    raise ValueError("Validité d'instance non binaire.")
                _, valid = schema.decode(raw, None if valid is None else valid.astype(bool))
                known[local] = valid.all()
                pred = masks[:, local].astype(bool) & valid
                pred_areas[:, local] = pred.sum(axis=(1, 2))
                values, counts = np.unique(raw[valid], return_counts=True)
                for value, count in zip(values, counts):
                    if value in gt_index:
                        gt_areas[gt_index[value], local] = count
                overlaps = np.zeros_like(intersections)
                for i, mask in enumerate(pred):
                    values, counts = np.unique(raw[mask], return_counts=True)
                    for value, count in zip(values, counts):
                        if value in gt_index:
                            overlaps[i, gt_index[value]] = count
                intersections += overlaps
                fragmented_gt += (overlaps > 0).sum(axis=0) > 1
                for i, oid in enumerate(ids):
                    target = (raw == mapping[oid][0]) & valid
                    multi_gt_overlap[i] += (overlaps[i] > 0).sum() > 1
                    if overlaps[i].sum() and (overlaps[i] == overlaps[i].max()).sum() == 1:
                        dominant[i, local] = gt_ids[int(overlaps[i].argmax())]
                    elif overlaps[i].sum():
                        ambiguous[i] += 1
                    rows.append({"object_id": oid, "z": z,
                                 "subset": "support" if z in meta["support_z"] else "query",
                                 "holdout": z in cfg["holdout_z"],
                                 "gt_visible_in_valid_region": bool(target.any()),
                                 "pred_empty": not bool(pred[i].any()),
                                 "dominant_gt_label": int(dominant[i, local]) if dominant[i, local] >= 0 else None,
                                 **confusion(pred[i], target, valid).scores(),
                                 **assd(pred[i], target, episode.spacing_zyx[1:] if episode.spacing_zyx else None,
                                        valid, cfg["assd_max_voxels"])})
            for i, oid in enumerate(ids):
                value = mapping[oid][0]
                j = gt_ids.index(value)
                visible = np.flatnonzero(gt_areas[j])
                after = np.arange(depth) > visible[-1] if len(visible) else np.zeros(depth, bool)
                absent = known & (gt_areas[j] == 0)
                switched = (dominant[i, 1:] >= 0) & (dominant[i, :-1] >= 0)
                switched &= dominant[i, 1:] != dominant[i, :-1]
                distances = {"assd": None, "assd_status": "voxel_limit"}
                if np.prod(episode.crop.shape) <= cfg["assd_max_voxels"] and known.all():
                    truth = np.stack([reader.plane(z, episode.crop) == value for z in range(*episode.crop.z)])
                    distances = assd(masks[i].astype(bool), truth, episode.spacing_zyx,
                                     max_voxels=cfg["assd_max_voxels"])
                elif not known.all():
                    distances["assd_status"] = "partial_validity"
                objects.append({"object_id": oid, "gt_label": value, **distances,
                                "identity_confusion_slices": int(((dominant[i] >= 0) & (dominant[i] != value)).sum()),
                                "identity_switches_adjacent": int(switched.sum()),
                                "ambiguous_dominance_slices": int(ambiguous[i]),
                                "multi_gt_overlap_slices": int(multi_gt_overlap[i]),
                                "predicted_slices_during_known_absence": int(((pred_areas[i] > 0) & absent).sum()),
                                "predicted_slices_after_last_visible": int(((pred_areas[i] > 0) & absent & after).sum()),
                                "predicted_voxels_after_last_visible": int(pred_areas[i, absent & after].sum())})
        union = pred_areas.sum(1)[:, None] + gt_areas.sum(1)[None, :] - intersections
        ious = np.divide(intersections, union, out=np.zeros_like(intersections, dtype=float), where=union > 0)
        pi, gi = linear_sum_assignment(-ious)
        matches = [(int(p), int(g)) for p, g in zip(pi, gi) if ious[p, g] >= cfg["instance_iou"]]
        present = np.flatnonzero(gt_areas.sum(1))
        found = {g for _, g in matches}
        small = {j for j in present if np.count_nonzero(gt_areas[j]) <= cfg["small_z"]}
        gt_rows = []
        for j in present:
            indices = np.flatnonzero(gt_areas[j])
            gt_rows.append({"gt_label": gt_ids[j], "detected": j in found,
                            "first_visible_z": int(indices[0])+episode.crop.z[0],
                            "last_visible_z": int(indices[-1])+episode.crop.z[0],
                            "visible_slices": len(indices), "z_span_slices": int(indices[-1]-indices[0]+1),
                            "visible_runs": int(1 + (np.diff(indices) > 1).sum()),
                            "extent_censored_by_validity": not bool(known.all()),
                            "touches_z_boundary": bool(indices[0] == 0 or indices[-1] == depth-1),
                            "multi_prediction_overlap_slices": int(fragmented_gt[j])})
        result = {"status": "evaluated", "scope": "all_valid_voxels_including_support_not_primary_holdout",
                  "matching": "one_to_one_volume_iou", "iou_threshold": cfg["instance_iou"],
                  "assd_unit": episode.unit or "voxel", "assd_connectivity": 1,
                  "gt_object_count": len(present), "matched_objects": len(matches),
                  "object_recall": len(matches)/len(present) if len(present) else None,
                  "false_positive_tracks": int((pred_areas.sum(1) > 0).sum())-len(matches),
                  "small_z_max_visible_slices": cfg["small_z"],
                  "small_object_recall": len(found & small)/len(small) if small and known.all() else None,
                  "small_object_status": "measured" if known.all() else "partial_validity",
                  "objects": objects, "gt_instances": gt_rows,
                  "matches": [{"object_id": ids[p], "gt_label": gt_ids[g], "iou": float(ious[p, g])}
                              for p, g in matches],
                  "presence_validity": "absence_only_on_fully_known_planes",
                  "identity_metrics": "dominant_overlap_with_declared_identity; not_anatomical_proof"}
        write_rows(output / "instance_slices.csv", rows)
        write_json(output / "instance_metrics.json", result)
        return result
    finally:
        masks._mmap.close()
