"""Une session indépendante par direction, événements ajoutés sans prompts futurs."""
from dataclasses import replace
import numpy as np
from ..contracts import PredictionFrame, Prompt


FLOOR = np.finfo(np.float32).min


def initializations(prompts: list[Prompt]) -> dict[int, Prompt]:
    initial = {p.object_id: p for p in prompts if p.action == "initialize"}
    if not initial or len(initial) != sum(p.action == "initialize" for p in prompts):
        raise ValueError("Une initialisation distincte par objet est requise.")
    if any(p.object_id not in initial for p in prompts):
        raise ValueError("Correction sans objet initialisé.")
    return initial


def _events(prompts, initial, reverse):
    events = {}
    for p in prompts:
        anchor = initial[p.object_id].z
        if p.action == "initialize" or (p.z < anchor if reverse else p.z > anchor):
            events.setdefault(p.z, []).append(p)
    return events


def decode_prompt(backend, frames, prompt: Prompt) -> PredictionFrame:
    stream = backend.propagate(frames, [replace(prompt, action="initialize")], prompt.z, False)
    try:
        frame = next(stream)
        if frame.index != prompt.z or frame.object_ids != (prompt.object_id,):
            raise RuntimeError("Le backend ne renvoie pas le support attendu.")
        return frame
    finally:
        stream.close()


def _copy_stream(backend, frames, events, reverse):
    active = {}
    indices = range(len(frames)-1, -1, -1) if reverse else range(len(frames))
    for z in indices:
        for prompt in events.get(z, []):
            active[prompt.object_id] = decode_prompt(backend, frames, prompt).logits[0].copy()
        if active:
            ids = tuple(sorted(active))
            yield PredictionFrame(z, ids, np.stack([active[oid] for oid in ids]))


def _memory_stream(backend, frames, events, reverse):
    if not hasattr(backend, "session"):
        raise ValueError("Le protocole interactif exige un backend avec sessions (SAM2 ou toy).")
    positions = sorted(events, reverse=reverse)
    step = -1 if reverse else 1
    with backend.session(frames) as session:
        for i, z in enumerate(positions):
            for prompt in events[z]:
                session.add(prompt)
            end = positions[i+1] - step if i+1 < len(positions) else (0 if reverse else len(frames)-1)
            yield from session.segment(z, end, reverse=reverse)


def propagate_into(backend, frames, prompts, protocol: dict, scores: np.ndarray) -> dict:
    initial = initializations(prompts)
    ids = tuple(sorted(initial))
    if scores.shape != (len(ids), *frames.shape):
        raise ValueError("Grille des scores incompatible.")
    scores[:] = FLOOR
    coverage = np.zeros((len(ids), len(frames)), bool)
    direction = protocol["direction"]
    passes = [False, True] if direction == "bidirectional" else [direction == "backward"]
    for reverse in passes:
        events = _events(prompts, initial, reverse)
        factory = _copy_stream if protocol["method"] == "copy" else _memory_stream
        stream = factory(backend, frames, events, reverse)
        try:
            for frame in stream:
                if (len(set(frame.object_ids)) != len(frame.object_ids)
                        or frame.logits.shape != (len(frame.object_ids), *frames.shape[1:])
                        or not np.isfinite(frame.logits).all()):
                    raise ValueError("Sortie interactive : identifiants, forme ou logits invalides.")
                for j, oid in enumerate(frame.object_ids):
                    if oid not in initial:
                        raise ValueError("Le backend a inventé un identifiant.")
                    index, anchor = ids.index(oid), initial[oid].z
                    if direction == "bidirectional" and reverse and frame.index >= anchor:
                        continue
                    if coverage[index, frame.index]:
                        raise RuntimeError("Coupe/objet écrit deux fois par le protocole.")
                    scores[index, frame.index] = frame.logits[j]
                    coverage[index, frame.index] = True
        finally:
            stream.close()
    expected = np.array([[direction == "bidirectional" or
                         (z >= initial[oid].z if direction == "forward" else z <= initial[oid].z)
                         for z in range(len(frames))] for oid in ids])
    if not np.array_equal(coverage, expected):
        raise RuntimeError("La propagation n'a pas couvert toutes les coupes attendues.")
    return {"object_ids": ids, "initialized_z_local": {oid: p.z for oid, p in initial.items()},
            "covered_frames_per_object": {oid: int(coverage[i].sum()) for i, oid in enumerate(ids)},
            "uninitialized_policy": "empty_output_is_not_evidence_of_absence",
            "bidirectional_merge": "forward_at_and_after_each_initialization; backward_before"}
