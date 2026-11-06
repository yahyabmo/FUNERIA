"""Budgeted discovery on scheduled planes, with one shared forward SAM2 session."""
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .contracts import PredictionFrame, Prompt
from .cubes.proposals import merge_proposal
from .geometry import Crop
from .preprocessing import RGBFrames


@dataclass(frozen=True)
class DiscoverySchedule:
    anchors: tuple[int, ...]
    max_new_per_anchor: int = 6
    max_objects: int = 30
    duplicate_overlap: float = .8
    known_overlap: float = .25

    def __post_init__(self):
        if (not self.anchors or any(type(z) is not int or z < 0 for z in self.anchors)
                or list(self.anchors) != sorted(set(self.anchors))):
            raise ValueError("Ancrages Z entiers, tries et sans doublons requis.")
        for name in ("max_new_per_anchor", "max_objects"):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 64:
                raise ValueError(f"{name} doit etre un entier entre 1 et 64.")
        for name in ("duplicate_overlap", "known_overlap"):
            if not np.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} doit etre fini dans ]0,1].")

    def validate_region(self, crop: Crop) -> None:
        if self.anchors[0] != crop.z[0] or self.anchors[-1] >= crop.z[1]:
            raise ValueError("Les ancrages doivent commencer au debut du crop et rester dedans.")


def select_proposals(stream, shape, known, schedule, active_count):
    proposals, offered, rejected = [], 0, 0
    with closing(stream):
        for mask, score in stream:
            if (mask.shape != shape or mask.dtype != bool or not mask.any()
                    or not np.isfinite(score)):
                raise ValueError("Proposition automatique invalide.")
            offered += 1
            if np.count_nonzero(mask & known) / int(mask.sum()) >= schedule.known_overlap:
                rejected += 1
                continue
            merge_proposal(proposals, mask, score, schedule.duplicate_overlap)
    proposals.sort(key=lambda proposal: proposal[1], reverse=True)
    budget = min(schedule.max_new_per_anchor, schedule.max_objects - active_count)
    selected = proposals[:budget]
    return selected, {"offered": offered, "known_overlap_rejected": rejected,
                      "deduplicated": offered - rejected - len(proposals),
                      "distinct": len(proposals), "selected": len(selected),
                      "budget_omitted": len(proposals) - len(selected)}


def explore(reader, crop, window, backend, store, schedule, threshold, out: Path):
    schedule.validate_region(crop)
    frames = RGBFrames(reader, crop, window)
    empty = lambda z: PredictionFrame(z, (), np.empty((0, *crop.shape[1:]), np.float32))
    pending, objects = empty(0), []
    anchors = [z - crop.z[0] for z in schedule.anchors]
    started = perf_counter()
    seeds_dir = out / "seeds"
    seeds_dir.mkdir()
    with backend.video.session(frames) as session, (out / "discovery.jsonl").open("w") as log:
        for step, anchor in enumerate(anchors):
            raw = reader.plane(anchor + crop.z[0], crop)
            known = (pending.logits > 0).any(axis=0) & (raw > threshold)
            selected, stats = select_proposals(
                backend.proposals(frames[anchor], raw), raw.shape, known, schedule, len(objects))
            seeds = {}
            for mask, score in selected:
                oid = len(objects) + 1
                session.add(Prompt(oid, anchor, "automatic_scheduled_mask", mask=mask))
                objects.append({"object_id": oid, "birth_z": anchor + crop.z[0],
                                "score": score, "seed_pixels": int(mask.sum())})
                seeds[f"object_{oid}"] = mask
            if seeds:
                np.savez_compressed(seeds_dir / f"z{anchor + crop.z[0]}.npz", **seeds)
            event = {"z": anchor + crop.z[0], **stats, "active_objects": len(objects)}
            log.write(json.dumps(event) + "\n")
            log.flush()
            print(f"Decouverte : {event}", flush=True)
            next_anchor = anchors[step + 1] if step + 1 < len(anchors) else None
            end = next_anchor if next_anchor is not None else len(frames) - 1
            stream = (session.segment(anchor, end) if objects else
                      (empty(index) for index in range(anchor, end + 1)))
            expected = iter(range(anchor, end + 1))
            with closing(stream):
                for frame in stream:
                    if (frame.index != next(expected, None)
                            or frame.object_ids != tuple(obj["object_id"] for obj in objects)
                            or frame.logits.shape != (len(objects), *crop.shape[1:])
                            or frame.logits.dtype.kind != "f" or not np.isfinite(frame.logits).all()):
                        raise ValueError("Propagation Z invalide ou incomplete.")
                    raw_plane = reader.plane(frame.index + crop.z[0], crop)
                    if not np.isfinite(raw_plane).all():
                        raise ValueError("Intensites NaN/Inf pendant le parcours Z.")
                    frame = PredictionFrame(frame.index, frame.object_ids,
                                            np.where(raw_plane > threshold, frame.logits, -1.))
                    if frame.index == next_anchor:
                        pending = frame
                    else:
                        store.write(frame)
                    if frame.index % 16 == 0 or frame.index == end:
                        print(f"Z={frame.index + crop.z[0]} objets={len(objects)} "
                              f"temps={perf_counter() - started:.1f}s", flush=True)
                if next(expected, None) is not None:
                    raise RuntimeError("Propagation Z incomplete.")
    return objects
