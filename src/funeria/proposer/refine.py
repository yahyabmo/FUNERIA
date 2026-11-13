"""Candidats -> SAM2.1 vidéo : prompt sur la coupe d'ancrage, propagation Z± bornée."""
from __future__ import annotations
from collections import defaultdict
import time
import numpy as np
from ..contracts import Prompt
from ..interactive.engine import Clip

MARGIN_Z = 3     # coupes tolérées au-delà de l'étendue Z proposée


def to_prompt(cand, mode: str, local_z: int) -> Prompt:
    if mode == "mask":
        if cand.mask is None:
            raise ValueError("Pas de masque grossier pour ce candidat.")
        return Prompt(cand.object_id, local_z, "proposer", mask=cand.mask)
    box = np.asarray(cand.box, np.float32)
    if mode == "box":
        return Prompt(cand.object_id, local_z, "proposer", box=box)
    point, label = np.array([cand.point], np.float32), np.array([1], np.int32)
    if mode == "point":
        return Prompt(cand.object_id, local_z, "proposer", point, label)
    if mode == "box_point":
        return Prompt(cand.object_id, local_z, "proposer", point, label, box)
    raise ValueError(mode)


def propagate_candidates(backend, frames, candidates, mode: str, n: int, write,
                         group_size: int = 24, margin: int = MARGIN_Z, log=print,
                         progress=None) -> dict:
    """Propage chaque candidat depuis sa coupe d'ancrage, par groupes d'une même coupe.

    `write(z, ids, logits)` reçoit chaque coupe locale, limitée à l'étendue Z de chaque objet
    (± margin). Retourne {identifiant: (z_min, z_max)} : coupes couvertes par chaque objet.
    """
    groups = defaultdict(list)
    for cand in candidates:
        groups[cand.z].append(cand)
    batches = [(z, g[i:i + group_size]) for z, g in sorted(groups.items())
               for i in range(0, len(g), group_size)]
    limits = {c.object_id: (max(0, c.z_range[0] - margin), min(n - 1, c.z_range[1] + margin))
              for c in candidates}
    def workload(z, group):
        lo = min(limits[c.object_id][0] for c in group)
        hi = max(limits[c.object_id][1] for c in group)
        return len(group) * (hi - lo + 1 + int(z > lo))

    work = [workload(z, group) for z, group in batches]
    started, done = time.perf_counter(), 0

    def report(completed, z=None):
        elapsed = time.perf_counter() - started
        if progress is not None:
            progress({"phase": "sam2", "completed_groups": completed, "total_groups": len(batches),
                      "key_index": z, "object_frames_done": done, "object_frames_total": sum(work),
                      "propagation_seconds": elapsed,
                      "estimated_remaining_seconds": elapsed * (sum(work) - done) / done
                      if done else None})

    report(0)

    def emit(z, ids, logits):
        keep = [k for k, oid in enumerate(ids) if limits[oid][0] <= z <= limits[oid][1]]
        if keep:
            write(z, [ids[k] for k in keep], logits[keep])

    for k, (z, group) in enumerate(batches, start=1):
        lo = min(limits[c.object_id][0] for c in group)
        hi = max(limits[c.object_id][1] for c in group)
        log(f"  groupe {k}/{len(batches)} : Z={z}, {len(group)} objet(s), étendue {lo}-{hi}")
        clip = Clip(frames, z, hi + 1)
        for f in backend.propagate(clip, [to_prompt(c, mode, 0) for c in group], 0, False):
            emit(z + f.index, f.object_ids, f.logits)
        if z > lo:
            clip = Clip(frames, lo, z + 1)
            last = z - lo
            for f in backend.propagate(clip, [to_prompt(c, mode, last) for c in group], last, True):
                if f.index != last:
                    emit(lo + f.index, f.object_ids, f.logits)
        done += work[k - 1]
        report(k, z)
        log(f"  terminé {k}/{len(batches)} : {time.perf_counter() - started:.1f} s cumulées")
    return limits


def refine(backend, frames, candidates, mode: str, shape, group_size: int = 24,
           log=print) -> np.ndarray:
    """Étiquettes uint32 sur la région ; conflit -> logit SAM2 le plus élevé."""
    labels = np.zeros(shape, np.uint32)
    best = np.full(shape, -np.inf, np.float16)

    def write(z, ids, logits):
        for oid, logit in zip(ids, logits):
            better = (logit > 0) & (logit > best[z])
            labels[z][better] = oid
            best[z][better] = logit[better]

    propagate_candidates(backend, frames, candidates, mode, shape[0], write, group_size,
                         MARGIN_Z, log)
    return labels
