"""Brique 5, étape 1 : suivi continu des os par SAM2 (un identifiant par os, par construction).

python -m funeria.proposer.suivi_cli --region R1 --tag s1

Au lieu d'une session SAM2 indépendante par coupe clé (± 8 coupes, puis fusion des copies), une
seule session monte en Z de coupe clé en coupe clé. À chaque coupe clé, les instances du U-Net
(mêmes réglages que la v7 : cœur 0,3, pré-fusion 0,6) sont associées aux os suivis par
appariement optimal sur l'IoU entre le masque prédit par SAM2 et l'instance :
- association avec IoU >= `garde` : rien à faire, la mémoire de SAM2 continue ;
- association avec `seuil` <= IoU < `garde` : l'os a dérivé, il est corrigé par la boîte de
  l'instance, sous le même identifiant ;
- instance sans os associé : un nouvel os démarre (boîte), sauf si elle est déjà couverte à
  50 % ou plus par les os suivis (c'est un fragment d'un os déjà suivi, pas un nouvel os) ;
- os dont SAM2 a perdu le masque : on l'associe par son dernier masque connu (8 coupes au plus)
  et on le relance par la boîte, sous le même identifiant ;
- os sans instance associée sur `arret` coupes clés de suite : il s'arrête.
Puis chaque os est prolongé sous sa coupe de naissance (propagation inverse sur `reach` coupes,
même identifiant). Les morceaux sont assemblés (logit maximal), puis séparés en 3D comme la v7.
Sortie : runs/proposer640/<région>/suivi_<tag>/labels.npy et result.json. R3 refusée.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..contracts import Prompt
from .merge import TrackStore


def box_prompt(oid, z, mask, action="initialize"):
    ys, xs = np.nonzero(mask)
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    return Prompt(oid, z, "suivi", box=box, action=action)


def iou_matrix(pred: dict, inst: np.ndarray):
    """IoU entre masques prédits {id: masque} et instances 1..n d'une coupe."""
    ids = sorted(pred)
    n = int(inst.max())
    mat = np.zeros((len(ids), n))
    if not ids or not n:
        return ids, mat
    area_i = np.bincount(inst.ravel(), minlength=n + 1)
    for r, oid in enumerate(ids):
        m = pred[oid]
        inter = np.bincount(inst[m], minlength=n + 1)
        union = m.sum() + area_i - inter
        mat[r] = (inter / np.maximum(union, 1))[1:]
    return ids, mat


def track(backend, frames, shape, labels_by_key, keys, reach=8, seuil=0.3, garde=0.7, arret=2,
          log=print):
    store = TrackStore(shape)
    births, misses, alive, next_id = {}, {}, set(), 1
    stats = dict(nouveaux=0, corrections=0, gardes=0, relances=0, absorbes=0, arrets=0)
    seen = {}                                      # os -> (dernier masque non vide, coupe)
    # Une correction sur une coupe déjà suivie doit devenir une coupe de conditionnement,
    # sinon SAM2 la recalcule (et l'efface) à la propagation suivante.
    backend.predictor.add_all_frames_to_correct_as_cond = True
    with backend.session(frames) as session:
        last = {}
        for i, k in enumerate(keys):
            inst = labels_by_key[i].astype(np.int64)
            inst_ids = [int(v) for v in np.unique(inst) if v]
            remap = np.zeros(int(inst.max()) + 1, np.int64)
            remap[inst_ids] = np.arange(1, len(inst_ids) + 1)
            inst = remap[inst]
            pred, lost = {}, set()
            for oid in alive:
                if oid in last and last[oid].any():
                    pred[oid] = last[oid]
                elif oid in seen and k - seen[oid][1] <= reach:
                    pred[oid], _ = seen[oid]
                    lost.add(oid)
            ids, mat = iou_matrix(pred, inst)
            matched_inst, matched_obj = set(), set()
            if len(ids) and mat.shape[1]:
                rows, cols = linear_sum_assignment(-mat)
                for r, c in zip(rows, cols):
                    if mat[r, c] >= seuil:
                        oid = ids[r]
                        matched_inst.add(c + 1)
                        matched_obj.add(oid)
                        misses[oid] = 0
                        if oid in lost:
                            session.add(box_prompt(oid, k, inst == c + 1, "correct"))
                            stats["relances"] += 1
                        elif mat[r, c] < garde:
                            session.add(box_prompt(oid, k, inst == c + 1, "correct"))
                            stats["corrections"] += 1
                        else:
                            stats["gardes"] += 1
            for oid in list(alive - matched_obj):
                misses[oid] = misses.get(oid, 0) + 1
                if misses[oid] >= arret or oid not in pred:
                    alive.discard(oid)
                    backend.predictor.remove_object(session.state, oid, strict=False,
                                                    need_output=False)
                    session.ids.discard(oid)
                    stats["arrets"] += 1
            covered = np.zeros(inst.shape, bool)
            for m in pred.values():
                covered |= m
            for c in range(1, int(inst.max()) + 1):
                part = inst == c
                if c in matched_inst or part.sum() < 50:
                    continue
                if (covered & part).sum() >= 0.5 * part.sum():
                    stats["absorbes"] += 1
                    continue
                session.add(box_prompt(next_id, k, part))
                births[next_id] = k
                alive.add(next_id)
                next_id += 1
                stats["nouveaux"] += 1
            if not alive:
                continue
            end = keys[i + 1] if i + 1 < len(keys) else shape[0] - 1
            last = {}
            for f in session.segment(k, end):
                keep = [j for j, oid in enumerate(f.object_ids) if oid in alive]
                if keep:
                    store.add(f.index, [f.object_ids[j] for j in keep], f.logits[keep])
                    for j in keep:
                        if (f.logits[j] > 0).any():
                            seen[f.object_ids[j]] = (f.logits[j] > 0, f.index)
                if f.index == end:
                    last = {oid: f.logits[j] > 0 for j, oid in enumerate(f.object_ids) if oid in alive}
            log(f"  coupe clé {k} : {len(alive)} os suivis, {stats}")
    # prolongement sous la coupe de naissance, même identifiant
    by_birth = {}
    for oid, k in births.items():
        by_birth.setdefault(k, []).append(oid)
    for k, oids in sorted(by_birth.items()):
        lo = max(0, k - reach)
        if k == lo:
            continue
        prompts = []
        for oid in oids:
            if k in store.planes.get(oid, {}):
                y0, x0, crop = store.planes[oid][k]
                mask = np.zeros(shape[1:], bool)
                mask[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop > 0
                if mask.sum() >= 50:
                    prompts.append(Prompt(oid, k - lo, "suivi", mask=mask))
        if not prompts:
            continue
        from ..interactive.engine import Clip
        for f in backend.propagate(Clip(frames, lo, k + 1), prompts, k - lo, True):
            z = lo + f.index
            if z == k:
                continue
            ok = [j for j, oid in enumerate(f.object_ids) if z not in store.planes.get(oid, {})]
            if ok:
                store.add(z, [f.object_ids[j] for j in ok], f.logits[ok])
    return store, stats
