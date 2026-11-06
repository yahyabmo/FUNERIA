from pathlib import Path
import numpy as np
import pytest
import tifffile
import yaml
from funeria.guided_demo import prepare
from funeria.io.json_utils import read_document
from funeria.io.manifest import load_episode
from funeria.prompts import load_prompts


@pytest.fixture
def sources(tmp_path):
    raw = np.zeros((8, 12, 16), np.uint16)
    raw[1:7, 2:5, 3:6] = 7
    raw[4:8, 7:10, 10:14] = 9
    tifffile.imwrite(tmp_path / "labels.tif", raw, photometric="minisblack")
    tifffile.imwrite(tmp_path / "image.tif", raw * 20, photometric="minisblack")
    spec = {"axes": "ZYX", "shape_zyx": list(raw.shape)}
    manifest = {"schema_version": 1, "episode_id": "test", "specimen_id": "test", "volume_id": "test",
                "split": "development", "image": {**spec, "path": "image.tif"},
                "crop": {"z": [3, 5], "y": [2, 10], "x": [2, 14]}, "anchor_z": 3,
                "prompts": "missing.json", "annotation": {**spec, "path": "labels.tif",
                    "exhaustive": True, "labels": {"foreground": [7, 9], "background": [0], "ignore": []}}}
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(manifest))
    engine = tmp_path / "engine.yaml"
    engine.write_text(yaml.safe_dump({"prediction": {"max_frames": 128}, "backend": {"name": "toy"}}))
    return source, engine, raw


def test_guided_masks_have_explicit_gt_origin_late_births_and_native_coordinates(sources, tmp_path):
    source, engine, raw = sources
    before = source.read_bytes()
    path = prepare(source, engine, tmp_path / "prepared", (1, 8), (1, 4), 2, 3)
    config = read_document(path)
    episode = load_episode(Path(config["manifest"]))
    prompts = load_prompts(episode, scheduled=True)
    assert [(p.object_id, p.z, p.origin) for p in prompts] == [
        (7, 0, "simulated_from_gt"), (9, 3, "simulated_from_gt")]
    np.testing.assert_array_equal(prompts[0].mask, raw[1] == 7)
    np.testing.assert_array_equal(prompts[1].mask, raw[4] == 9)
    assert config["protocol"]["oracle"] and config["protocol"]["direction"] == "forward"
    assert episode.crop.shape == (7, 12, 16)
    assert episode.annotation["object_labels"] == {7: [7], 9: [9]}
    assert source.read_bytes() == before
    with pytest.raises(FileExistsError):
        prepare(source, engine, tmp_path / "prepared", (1, 8), (1, 4), 2, 3)


def test_guided_budget_failure_does_not_silently_drop_annotations(sources, tmp_path):
    source, engine, _ = sources
    with pytest.raises(ValueError, match="Aucun tronquage"):
        prepare(source, engine, tmp_path / "prepared", (1, 8), (1, 4), 2, 1)
    assert not (tmp_path / "prepared").exists()


def test_guided_supports_must_start_at_the_region_boundary(sources, tmp_path):
    source, engine, _ = sources
    with pytest.raises(ValueError, match="premier support"):
        prepare(source, engine, tmp_path / "prepared", (1, 8), (4,), 2, 3)
