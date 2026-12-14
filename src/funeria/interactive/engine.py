"""Prompts manuels -> SAM2.1 vidéo, propagation avant/arrière et Dice contre le GT."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..contracts import Prompt


@dataclass
class ObjectPrompt:
    positive: list = field(default_factory=list)  # [(y, x)] locaux
    negative: list = field(default_factory=list)
    box: tuple | None = None                       # (y0, x0, y1, x1) locaux

    def to_prompt(self, object_id: int, z: int) -> Prompt:
        pts = [(x, y) for y, x in self.positive + self.negative]
        labels = [1] * len(self.positive) + [0] * len(self.negative)
        box = None
        if self.box is not None:
            y0, x0, y1, x1 = self.box
            box = np.array([x0, y0, x1, y1], dtype=np.float32)
        return Prompt(object_id, z, "manual",
                      np.array(pts, np.float32) if pts else None,
                      np.array(labels, np.int32) if pts else None, box)


class Clip:
    """Sous-séquence [start, stop) d'une source de coupes RGB8."""
    def __init__(self, frames, start: int, stop: int):
        self.frames, self.start = frames, start
        self.shape = (stop - start, *frames.shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index: int):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.frames[self.start + index]


def load_backend(checkpoint: str, model_config: str, device: str = "cuda", lora=None):
    from ..backends.sam2_backend import Sam2Backend
    # Mêmes réglages que les campagnes zeroshot640 (fp32, attention mémoire « math »).
    backend = Sam2Backend(checkpoint, model_config, device=device, precision="float32",
                          offload_state=True, memory_attention_kernel="math")
    if lora:                                    # brique 3 : LoRA (proposer.sam2_lora)
        from ..proposer.sam2_lora import load_lora
        load_lora(backend.predictor, lora)
        backend.info["lora"] = str(lora)
    return backend


def segment(backend, frames, objects: dict[int, ObjectPrompt], z: int, before: int, after: int):
    """Produit (z_local, ids, masques bool [n, H, W]) : coupe prompt, puis Z+ puis Z-."""
    prompts_at = lambda local: [o.to_prompt(i, local) for i, o in objects.items()]
    n = len(frames)
    stop = min(n, z + max(after, 0) + 1)
    for frame in backend.propagate(Clip(frames, z, stop), prompts_at(0), 0, False):
        yield z + frame.index, frame.object_ids, frame.logits > 0
    start = max(0, z - max(before, 0))
    if z - start >= 1:
        last = z - start
        clip = Clip(frames, start, z + 1)
        for frame in backend.propagate(clip, prompts_at(last), last, True):
            if frame.index != last:
                yield start + frame.index, frame.object_ids, frame.logits > 0


def matched_label(labels: np.ndarray, z: int, prompt: ObjectPrompt) -> int:
    """Label GT visé : sous le 1er point positif, sinon majoritaire dans la boîte."""
    plane = labels[z]
    if prompt.positive:
        y, x = (int(round(v)) for v in prompt.positive[0])
        if 0 <= y < plane.shape[0] and 0 <= x < plane.shape[1] and plane[y, x]:
            return int(plane[y, x])
    if prompt.box is not None:
        y0, x0, y1, x1 = (int(round(v)) for v in prompt.box)
        inside = plane[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]
        ids, counts = np.unique(inside[inside > 0], return_counts=True)
        if len(ids):
            return int(ids[counts.argmax()])
    return 0


def dice_report(pred: np.ndarray, labels: np.ndarray, matches: dict[int, int],
                zs: list[int], offset_z: int) -> str:
    """Dice 3D par objet, limité aux coupes effectivement segmentées."""
    if not zs:
        return "Aucune coupe segmentée."
    sl = slice(min(zs), max(zs) + 1)
    p, g = pred[sl], labels[sl]
    lines = [f"Coupes Z {min(zs) + offset_z}–{max(zs) + offset_z} ({len(zs)})"]
    for obj, gt in sorted(matches.items()):
        pm = p == obj
        if not gt:
            lines.append(f"objet {obj} : aucun os GT sous le prompt ({int(pm.sum())} px prédits)")
            continue
        gm = g == gt
        total = int(pm.sum()) + int(gm.sum())
        dice = 2 * int((pm & gm).sum()) / total if total else float("nan")
        lines.append(f"objet {obj} → GT {gt} : Dice {dice:.3f}")
    return "\n".join(lines)
