from types import SimpleNamespace
import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("skimage")
from funeria.contracts import PredictionFrame
from funeria.proposer.contact import contact_links, contacts
from funeria.proposer.instances import Candidate
from funeria.proposer.merge import (TrackStore, combine, compact, merge_groups,
                                    overlap_stats)
from funeria.proposer.refine import refine
from funeria.proposer.stride import (fusion_report, key_slices, segment, slice_candidates,
                                     slice_labels)


class ComponentBackend:
    """Suit la composante 2D du volume sous le prompt (comme un SAM2 qui segmente l'os entier)."""

    def __init__(self, volume):
        self.cc = [ndimage.label(plane)[0] for plane in volume]

    def seed(self, z, prompt):
        if prompt.mask is not None:
            y, x = np.argwhere(prompt.mask)[0]
        elif prompt.points is not None:
            x, y = prompt.points[0]
        else:
            x, y = (prompt.box[0] + prompt.box[2]) / 2, (prompt.box[1] + prompt.box[3]) / 2
        label = self.cc[z][int(round(y)), int(round(x))]
        return self.cc[z] == label if label else np.zeros(self.cc[z].shape, bool)

    def follow(self, z, previous):
        counts = np.bincount(self.cc[z][previous], minlength=2)[1:]
        if not previous.any() or not counts.any():
            return np.zeros(previous.shape, bool)
        return self.cc[z] == int(counts.argmax()) + 1

    def propagate(self, clip, prompts, anchor, reverse):
        masks = {p.object_id: self.seed(clip.start + anchor, p) for p in prompts}
        ids = tuple(masks)
        indices = range(anchor, -1, -1) if reverse else range(anchor, len(clip))
        for index in indices:
            if index != anchor:
                masks = {oid: self.follow(clip.start + index, m) for oid, m in masks.items()}
            logits = np.stack([np.where(masks[oid], 5.0, -5.0) for oid in ids]).astype(np.float32)
            yield PredictionFrame(index, ids, logits)


class TightBackend:
    """SAM2 collé au prompt : le masque ne sort jamais de la boîte, comme avec une boîte serrée."""

    def __init__(self, volume):
        self.volume = volume

    def propagate(self, clip, prompts, anchor, reverse):
        ids = tuple(p.object_id for p in prompts)
        inside = {}
        for p in prompts:
            x0, y0, x1, y1 = (int(v) for v in p.box)
            inside[p.object_id] = np.zeros(self.volume.shape[1:], bool)
            inside[p.object_id][y0:y1 + 1, x0:x1 + 1] = True
        indices = range(anchor, -1, -1) if reverse else range(anchor, len(clip))
        for index in indices:
            plane = self.volume[clip.start + index]
            logits = np.stack([np.where(inside[oid] & plane, 5.0, -5.0) for oid in ids])
            yield PredictionFrame(index, ids, logits.astype(np.float32))


def blob_volume(n=12, size=40):
    """Os X (grand, toutes les coupes) et os Y (petit, coupes 2 à 9)."""
    volume = np.zeros((n, size, size), bool)
    volume[:, 5:20, 5:30] = True
    volume[2:10, 28:36, 28:36] = True
    return volume


def over_segmented(keys, size=40):
    """Instances 2D « U-Net » : X coupé en deux moitiés, Y entier sur les coupes où il existe.

    Identifiants uniques sur toutes les coupes, comme `slice_labels`.
    """
    out, nxt = [], 1
    for z in keys:
        labels = np.zeros((size, size), np.uint32)
        labels[5:20, 5:17] = nxt
        labels[5:20, 17:30] = nxt + 1
        nxt += 2
        if 2 <= z < 10:
            labels[28:36, 28:36] = nxt
            nxt += 1
        out.append(labels)
    return out


def test_key_slices():
    assert key_slices(128, 8) == list(range(4, 128, 8))
    assert key_slices(10, 8) == [4, 9]          # reste > P/2 : dernière coupe ajoutée
    assert key_slices(3, 8) == [2]
    assert key_slices(5, 1) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        key_slices(10, 0)


def test_slice_labels_and_candidates():
    prob = np.zeros((2, 2, 30, 30), np.float32)
    prob[:, 0, 5:15, 5:15] = 0.9               # un os sur la 1re coupe clé
    prob[:, 1, 5:15, 5:12] = 0.9               # deux os sur la 2e
    prob[:, 1, 20:28, 20:28] = 0.9
    labels = slice_labels(prob)
    assert [int(lab.max()) for lab in labels] == [1, 3]   # identifiants uniques d'une coupe à l'autre
    assert set(np.unique(labels[0])) & set(np.unique(labels[1])) == {0}
    cands = slice_candidates(labels, [3, 9], n=12, reach=4, with_mask=True)
    assert [c.object_id for c in cands] == [1, 2, 3]
    assert [c.z for c in cands] == [3, 9, 9]
    assert cands[0].z_range == (0, 7) and cands[1].z_range == (5, 11)
    for c in cands:
        x, y = c.point
        assert c.mask[int(y), int(x)]
        x0, y0, x1, y1 = c.box
        assert c.mask[int(y0):int(y1) + 1, int(x0):int(x1) + 1].sum() == c.mask.sum()
    assert slice_candidates(labels, [3, 9], 12, 4)[0].mask is None


def synthetic_store():
    def square(y, x, size=6):
        logit = np.full((size, size), 3.0, np.float16)
        return y, x, logit

    store = TrackStore((8, 30, 30))
    for z in range(0, 4):                       # 1 et 2 : même os, 2 décalé d'un pixel
        store.planes[1][z] = square(5, 5)
    for z in range(2, 6):
        store.planes[2][z] = square(6, 5)
    for z in range(0, 8):                       # 3 : autre os
        store.planes[3][z] = square(20, 20)
    for z in range(0, 4):                       # 4 : recouvre à peine l'os de 1
        store.planes[4][z] = square(5, 9)
    for z in range(4, 8):                       # 5 : relais, ne rencontre que 2
        store.planes[5][z] = square(6, 6)
    limits = {1: (0, 3), 2: (2, 5), 3: (0, 7), 4: (0, 3), 5: (4, 7)}
    return store, limits


def test_overlap_and_merge_groups():
    store, limits = synthetic_store()
    stats = overlap_stats(store, limits)
    shared, area_a, area_b = stats[1, 2]
    assert (shared, area_a, area_b) == (2 * 30, 2 * 36, 2 * 36)
    assert (1, 3) not in stats
    group = merge_groups(limits, stats, iou=0.5)
    assert group == {1: 1, 2: 1, 3: 3, 4: 4, 5: 1}      # 5 rejoint 1 via 2 (transitivité)
    assert merge_groups(limits, stats, iou=0.9)[2] == 2
    assert merge_groups(limits, stats, iou=0.9, contain=0.8)[2] == 1
    linked = merge_groups(limits, stats, iou=0.9, links=[(3, 4, 0.5), (4, 5, 0.1)])
    assert linked == {1: 1, 2: 2, 3: 3, 4: 3, 5: 3}         # liens d'office, transitifs


def test_combine_and_compact():
    store, limits = synthetic_store()
    group = merge_groups(limits, overlap_stats(store, limits), iou=0.5)
    labels = combine(store, group, (8, 30, 30))
    assert set(np.unique(labels)) == {0, 1, 3, 4}
    assert labels[0, 20, 20] == 3 and labels[7, 6, 6] == 1
    assert labels[1, 5, 5] == 1 and labels[1, 5, 12] == 4 and labels[1, 5, 8] == 1
    compacted, mapping = compact(labels)
    assert set(np.unique(compacted)) == {0, 1, 2, 3} and mapping == {1: 1, 3: 2, 4: 3}
    assert compact(np.zeros((2, 3, 3), np.uint32))[0].max() == 0


@pytest.mark.parametrize("mode", ["point", "box", "box_point", "mask"])
def test_segment_merges_duplicates_into_one_id(mode):
    volume = blob_volume()
    keys = key_slices(12, 4)
    frames = SimpleNamespace(shape=volume.shape)
    out = segment(ComponentBackend(volume), frames, volume.shape, over_segmented(keys), keys,
                  mode, reach=4, log=lambda *a: None)
    merged = out["merged"]
    assert len(np.unique(merged)) - 1 == 2
    x_ids, y_ids = np.unique(merged[:, 5:20, 5:30]), np.unique(merged[2:10, 28:36, 28:36])
    assert list(x_ids[x_ids > 0]) == [merged[0, 10, 10]] and len(y_ids) == 1
    assert ((merged > 0) == volume).mean() > 0.99
    assert len(np.unique(out["separate"])) - 1 > 2          # sans fusion : un os, plusieurs ID
    report = fusion_report(out["candidates"], out["group"])
    assert len(report["candidates"]) == len(out["candidates"]) == 2 * len(keys) + 2
    assert sorted(len(ids) for ids in report["groups"].values()) == [2, len(out["candidates"]) - 2]


def test_contacts_and_links():
    labels = np.zeros((12, 12), np.uint32)
    labels[2:8, 1:5] = 1
    labels[2:8, 5:9] = 2                        # frontière 1|2 : 6 paires de pixels
    labels[9:11, 1:3] = 3
    labels[9:11, 3:5] = 4                       # frontière 3|4 : 2 paires, trop courte
    core = np.zeros(labels.shape, np.float32)
    core[2:8, 4:6] = 0.8
    core[9:11, 2:4] = 0.9
    assert contacts(labels, core) == {(1, 2): (6, pytest.approx(0.8)),
                                      (3, 4): (2, pytest.approx(0.9))}
    prob = np.stack([np.ones((1, 12, 12), np.float32), core[None]])
    assert contact_links([labels], prob, 0.5) == [(1, 2, 0.8)]
    assert contact_links([labels], prob, 0.0) == [(1, 2, 0.8)]
    assert contact_links([labels], prob, 0.9) == []
    assert contacts(np.zeros((5, 5), np.uint32), core[:5, :5]) == {}


def test_contact_links_merge_fragments_that_sam2_keeps_apart():
    volume = blob_volume()
    keys = key_slices(12, 4)
    labels = over_segmented(keys)
    prob = np.zeros((2, len(keys), 40, 40), np.float32)
    prob[0, :, 5:20, 5:30] = 1
    prob[1, :, 5:20, 5:30] = 0.9               # cœur d'os continu à travers la frontière de X
    links = contact_links(labels, prob, 0.5)
    assert len(links) == len(keys)              # une paire de moitiés par coupe clé, Y est isolé
    frames, quiet = SimpleNamespace(shape=volume.shape), lambda *a: None
    alone = segment(TightBackend(volume), frames, volume.shape, labels, keys, "box", 4, log=quiet)
    linked = segment(TightBackend(volume), frames, volume.shape, labels, keys, "box", 4,
                     log=quiet, links=links)
    assert len(np.unique(alone["merged"])) - 1 == 3        # moitiés gauche, droite, et Y
    assert len(np.unique(linked["merged"])) - 1 == 2       # moitiés réunies sous un ID
    assert ((linked["merged"] > 0) == volume).mean() > 0.99
    assert contact_links(labels, prob * np.array([1, 0.05])[:, None, None, None], 0.2) == []
    report = fusion_report(linked["candidates"], linked["group"], links)
    assert report["contacts"] == [list(link) for link in links]


def test_segment_without_instances():
    volume = blob_volume()
    keys = key_slices(12, 4)
    empty = [np.zeros((40, 40), np.uint32) for _ in keys]
    out = segment(ComponentBackend(volume), SimpleNamespace(shape=volume.shape), volume.shape,
                  empty, keys, "point", reach=4, log=lambda *a: None)
    assert out["merged"].max() == 0 and out["candidates"] == []


def test_refine_keeps_one_id_per_candidate():
    volume = blob_volume()
    frames = SimpleNamespace(shape=volume.shape)
    cands = [Candidate(1, 5, np.array([5, 5, 29, 19], np.float32), (15.0, 12.0), None, (0, 11)),
             Candidate(2, 5, np.array([28, 28, 35, 35], np.float32), (31.0, 31.0), None, (2, 9))]
    labels = refine(ComponentBackend(volume), frames, cands, "box_point", volume.shape,
                    log=lambda *a: None)
    assert set(np.unique(labels[:, 5:20, 5:30])) == {1}
    assert set(np.unique(labels[2:10, 28:36, 28:36])) == {2}
    assert labels[0, 30, 30] == 0


def test_long_relay_keeps_global_ids_and_reports_completed_work():
    volume = blob_volume(n=64)
    keys, updates = key_slices(64, 8), []
    out = segment(ComponentBackend(volume), SimpleNamespace(shape=volume.shape), volume.shape,
                  over_segmented(keys), keys, "box", reach=8, group_size=1,
                  log=lambda *a: None, progress=updates.append)
    assert np.unique(out["merged"][:, 5:20, 5:30]).size == 1
    assert (out["merged"][:, 5:20, 5:30] > 0).all()
    np.testing.assert_array_equal(out["merged"] > 0, out["separate"] > 0)
    reports = [r for r in updates if r["phase"] == "sam2"]
    total = len(out["candidates"])
    assert [r["completed_groups"] for r in reports] == list(range(total + 1))
    assert reports[-1]["object_frames_done"] == reports[-1]["object_frames_total"]
    assert reports[-1]["estimated_remaining_seconds"] == 0
    assert reports[0]["estimated_remaining_seconds"] is None
    assert updates[-1]["phase"] == "fusion"
