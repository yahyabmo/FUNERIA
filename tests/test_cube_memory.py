import json
import numpy as np
import pytest
from funeria.cubes.geometry import CubeOptions
from funeria.cubes.memory import ObjectMemory
from funeria.geometry import Crop
from funeria.io.json_utils import read_document


def options(**changes):
    return CubeOptions(min_overlap_voxels=2, match_iou=0.4, **changes)


def test_revisit_recognizes_object_after_an_unrelated_cube(tmp_path):
    region = Crop((10, 16), (20, 26), (30, 46))
    first = Crop(region.z, region.y, (30, 38))
    remote = Crop(region.z, region.y, (38, 46))
    revisit = Crop(region.z, region.y, (34, 42))
    source = {"kind": "synthetic"}
    with ObjectMemory(tmp_path / "predictions", region, options()) as memory:
        a = np.zeros(first.shape, bool)
        a[1:3, 1:3, :] = True
        assert memory.observe(a, first, 0, source) == 1
        memory.finish_cube(first, 0)
        b = np.zeros(remote.shape, bool)
        b[3:5, 3:5, :] = True
        assert memory.observe(b, remote, 1, source) == 2
        memory.finish_cube(remote, 1)
        assert memory.observe(a, revisit, 2, source) == 1
        memory.finish_cube(revisit, 2)
        assert len(memory.objects) == 2
        assert memory.objects[1]["bbox_zyx"] == [[11, 13], [21, 23], [30, 42]]
        assert memory.objects[1]["voxels"] == 48
        assert memory.objects[1]["cubes"] == [0, 2]
        memory.finish({"volume_id": "synthetic", "source_shape_zyx": (20, 30, 50)})
    registry = read_document(tmp_path / "predictions/objects.json")
    assert registry["decisions"] == {"new": 2, "matched": 1}
    labels = np.load(tmp_path / "predictions/instances.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "predictions/union.npy"), labels > 0)
    assert read_document(tmp_path / "predictions/metadata.json")["identity_validated"] is False


def test_disjoint_observations_do_not_get_same_identity_without_evidence(tmp_path):
    region = Crop((0, 4), (0, 4), (0, 10))
    a, b = Crop(region.z, region.y, (0, 4)), Crop(region.z, region.y, (6, 10))
    with ObjectMemory(tmp_path / "predictions", region, options()) as memory:
        mask = np.ones(a.shape, bool)
        assert memory.observe(mask, a, 0, {}) == 1
        assert memory.observe(mask, b, 1, {}) == 2
        with pytest.raises(RuntimeError, match="incomplète"):
            memory.finish({})
        assert not (memory.path / "metadata.json").exists()


def test_bridge_between_two_objects_is_logged_and_never_merges_labels(tmp_path):
    region = Crop((0, 4), (0, 4), (0, 6))
    first = np.zeros(region.shape, bool)
    first[:, :, :2] = True
    second = np.zeros(region.shape, bool)
    second[:, :, 4:] = True
    with ObjectMemory(tmp_path / "predictions", region, options()) as memory:
        memory.observe(first, region, 0, {})
        memory.observe(second, region, 0, {})
        before = memory.labels(region)
        assert memory.observe(np.ones(region.shape, bool), region, 1, {}) is None
        np.testing.assert_array_equal(memory.labels(region), before)
        assert len(memory.objects) == 2
    events = [json.loads(line) for line in
              (tmp_path / "predictions/observations.jsonl").read_text().splitlines()]
    assert events[-1]["decision"] == "ambiguous_multiple_objects"


def test_weak_overlap_and_lost_seed_are_not_silent_new_objects(tmp_path):
    region = Crop((0, 4), (0, 4), (0, 8))
    first = np.zeros(region.shape, bool)
    first[:, :, :2] = True
    weak = np.zeros(region.shape, bool)
    weak[0, 0, 1:4] = True
    lost = np.zeros(region.shape, bool)
    lost[:, :, 6:] = True
    with ObjectMemory(tmp_path / "predictions", region, options()) as memory:
        memory.observe(first, region, 0, {})
        assert memory.observe(weak, region, 1, {}) is None
        assert memory.observe(lost, region, 1, {}, preferred_id=1) is None
        assert memory.decisions["insufficient_overlap"] == 1
        assert memory.decisions["lost_seed"] == 1
        assert len(memory.objects) == 1
        with pytest.raises(ValueError):
            memory.observe(first.astype(np.uint8), region, 2, {})
        with pytest.raises(ValueError):
            memory.labels(Crop((0, 5), region.y, region.x))
