from copy import deepcopy
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt
from funeria.experiments.config import normalize
from funeria.experiments.preparation import prepare_case
from funeria.experiments.selection import negative_support
from funeria.experiments.source import build_context
from funeria.experiments.supports import build_support, generate_supports
from funeria.io.json_utils import read_document
from funeria.io.manifest import load_episode
from funeria.prompts import load_prompts


def test_negative_ring_is_valid_spread_and_deterministic():
    region = np.zeros((30, 40), bool)
    region[10:20, 15:25] = True
    valid = np.ones_like(region)
    valid[:10, :20] = False
    points = negative_support(region, valid, 4, 3)
    assert points == negative_support(region, valid, 4, 3)
    assert len({tuple(p) for p in points}) == 4
    distance = distance_transform_edt(~region)
    for x, y in points:
        assert valid[y, x] and not region[y, x]
        assert 3 <= distance[y, x] < 4
    assert min(x for x, y in points) < 15 < max(x for x, y in points)
    assert min(y for x, y in points) < 10 < max(y for x, y in points)


def test_insufficient_negative_candidates_is_explicit():
    with pytest.raises(ValueError, match="négatifs valides"):
        negative_support(np.ones((10, 10), bool), np.ones((10, 10), bool), 4, 3)


@pytest.mark.parametrize("mode", ["gt_points", "gt_boxes"])
def test_negative_prompts_global_coordinates_and_anchor_only(scene, monkeypatch, mode):
    from funeria.io.tiff import TiffVolume
    root, cfg, _, raw = scene
    cfg["region"].update(x=[2, 62], y=[2, 46])
    cfg["objects"].update(mode=mode, negative_points=4, negative_margin=3)
    context = build_context(cfg, root)
    calls = []
    original = TiffVolume.plane

    def spy(self, z, crop=None):
        calls.append(z)
        return original(self, z, crop)

    monkeypatch.setattr(TiffVolume, "plane", spy)
    document, _ = generate_supports(context, cfg["objects"])
    assert calls == [50]
    for p in document["objects"]:
        assert p["labels"] == [1, 0, 0, 0, 0]
        for (x, y), label in zip(p["points"], p["labels"]):
            assert (raw[50, y, x] == p["object_id"]) == bool(label)
        if mode == "gt_boxes":
            ys, xs = np.where(raw[50] == p["object_id"])
            assert p["box"] == [xs.min(), ys.min(), xs.max(), ys.max()]
    prepare_case(cfg, root, root / "prepared")
    parsed = load_prompts(load_episode(root / "prepared/inputs/manifest.yaml"))
    assert all(len(p.points) == 5 for p in parsed)
    assert all((p.box is not None) == (mode == "gt_boxes") for p in parsed)


def test_temporal_negative_prompts_exclude_holdout(scene):
    root, cfg, _, raw = scene
    cfg["objects"].update(mode="gt_boxes", negative_points=4, negative_margin=3)
    cfg["protocol"].update(enabled=True, oracle=True, persistent_instances=True,
                           initialization="per_object_max", holdout_z=[44, 47, 50])
    prepare_case(cfg, root, root / "prepared")
    document = read_document(root / "prepared/inputs/prompts.json")
    assert document["generation"]["negative_points"] == 4
    for p in document["objects"]:
        assert p["z"] not in [44, 47, 50]
        for (x, y), label in zip(p["points"], p["labels"]):
            assert (raw[p["z"], y, x] == p["object_id"]) == bool(label)


def test_negative_prompts_require_known_background(scene):
    root, cfg, _, raw = scene
    cfg["objects"].update(negative_points=4, negative_margin=3)
    context = build_context(cfg, root)
    context.annotation["exhaustive"] = False
    with pytest.raises(ValueError, match="validité explicite"):
        build_support(context, raw[50], np.ones_like(raw[50], bool), 1, cfg["objects"])


def test_negative_points_do_not_use_ignored_labels(scene):
    root, cfg, _, _ = scene
    cfg["objects"].update(mode="gt_boxes", negative_points=4, negative_margin=3)
    context = build_context(cfg, root)
    raw = np.zeros((48, 64), np.uint16)
    raw[15:25, 25:35] = 1
    raw[:15] = 99
    valid = raw != 99
    geometry = build_support(context, raw, valid, 1, cfg["objects"])
    for (x, y), label in zip(geometry["points"], geometry["labels"]):
        assert valid[y, x]
        assert (raw[y, x] == 1) == bool(label)


def test_internal_campaign_keeps_controls_and_protocols():
    from pathlib import Path
    from funeria.experiments.config import load_config
    from funeria.experiments.variants import expand
    config = load_config(Path(__file__).resolve().parents[2] / "configs/propagation_internal.yaml")
    variants = dict(expand(config))
    assert len(variants) == 15
    assert variants["E1_points"]["objects"]["mode"] == "gt_points"
    assert variants["E1_points"]["objects"]["negative_points"] == 0
    assert variants["E1_boxes"]["objects"]["negative_points"] == 0
    assert variants["E1_object_max"]["objects"]["negative_points"] == 4
    assert variants["E0_first_oracle"]["protocol"]["initialization"] == "first"
    assert variants["E5_adaptive_cycle"]["protocol"]["corrections"] == "adaptive_cycle"
    for cfg in variants.values():
        assert cfg["protocol"]["holdout_z"] == [305, 315, 325, 335]
        assert cfg["evaluation"]["mode"] == "foreground"
        assert cfg["objects"]["ids"] == [28, 104, 225, 231, 305, 355]


@pytest.mark.parametrize("update", [
    {"negative_points": -1}, {"negative_points": True}, {"negative_points": 1.5},
    {"negative_margin": 0}, {"negative_margin": True},
    {"mode": "existing", "negative_points": 4},
])
def test_invalid_negative_configuration(scene, update):
    _, cfg, *_ = scene
    cfg = deepcopy(cfg)
    cfg["objects"].update(update)
    with pytest.raises(ValueError):
        normalize(cfg)
