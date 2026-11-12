"""Candidats -> SAM2.1 vidéo : prompt sur la coupe d'ancrage, propagation Z± bornée."""
from __future__ import annotations
from collections import defaultdict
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
    if mode == "box_point":
        return Prompt(cand.object_id, local_z, "proposer",
                      np.array([cand.point], np.float32), np.array([1], np.int32), box)
    raise ValueError(mode)


def refine(backend, frames, candidates, mode: str, shape, group_size: int = 24,
           log=print) -> np.ndarray:
    """Étiquettes uint32 sur la région ; conflit -> logit SAM2 le plus élevé."""
    n = shape[0]
    labels = np.zeros(shape, np.uint32)
    best = np.full(shape, -np.inf, np.float16)
    groups = defaultdict(list)
    for cand in candidates:
        groups[cand.z].append(cand)
    batches = [(z, g[i:i + group_size]) for z, g in sorted(groups.items())
               for i in range(0, len(g), group_size)]
    limits = {c.object_id: (max(0, c.z_range[0] - MARGIN_Z), min(n - 1, c.z_range[1] + MARGIN_Z))
              for c in candidates}

    def write(z, ids, logits):
        for oid, logit in zip(ids, logits):
            lo, hi = limits[oid]
            if not lo <= z <= hi:
                continue
            better = (logit > 0) & (logit > best[z])
            labels[z][better] = oid
            best[z][better] = logit[better]

    for k, (z, group) in enumerate(batches, start=1):
        lo = min(limits[c.object_id][0] for c in group)
        hi = max(limits[c.object_id][1] for c in group)
        log(f"  groupe {k}/{len(batches)} : Z={z}, {len(group)} objet(s), étendue {lo}-{hi}")
        clip = Clip(frames, z, hi + 1)
        for f in backend.propagate(clip, [to_prompt(c, mode, 0) for c in group], 0, False):
            write(z + f.index, f.object_ids, f.logits)
        if z > lo:
            clip = Clip(frames, lo, z + 1)
            last = z - lo
            for f in backend.propagate(clip, [to_prompt(c, mode, last) for c in group], last, True):
                if f.index != last:
                    write(lo + f.index, f.object_ids, f.logits)
    return labels
