"""Doubles synthétiques : ces tests ne mesurent pas la qualité du réseau SAM2."""
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import pytest
import tifffile
import yaml
from funeria import cube_discovery
from funeria.contracts import PredictionFrame
from funeria.cubes.explorer import CubeExplorer
from funeria.cubes.geometry import CubeOptions, oriented
from funeria.cubes.memory import ObjectMemory
from funeria.geometry import Crop
from funeria.io.json_utils import read_document
from funeria.io.comparison import load_comparison
from funeria.preprocessing import IntensityWindow


class SyntheticBackend:
    instances = []

    def __init__(self, *args):
        self.closed = False
        self.shapes = set()
        self.instances.append(self)

    def describe(self):
        return {"name": "synthetic_test_not_sam"}

    def proposals(self, rgb, raw):
        for value in np.unique(raw):
            if value > 60:
                # Deux prompts sur le même objet ne doivent pas créer deux identités.
                yield raw == value, 0.9
                yield raw == value, 0.8

    def propagate(self, frames, prompts, anchor, reverse):
        self.shapes.add(frames.shape)
        values, counts = np.unique(frames.planes[anchor][prompts[0].mask], return_counts=True)
        value = values[counts.argmax()]
        indices = range(anchor, -1, -1) if reverse else range(anchor, len(frames))
        for index in indices:
            mask = frames.planes[index] == value
            yield PredictionFrame(index, (1,), np.where(mask[None], 1, -1).astype(np.float32))

    def close(self):
        self.closed = True


@pytest.fixture
def cube_case(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    raw = np.zeros((10, 14, 20), np.uint16)
    raw[2:7, 3:6, 3:19] = 100
    raw[5:9, 9:11, 13:18] = 200
    tifffile.imwrite(tmp_path / "image.tif", raw, photometric="minisblack")
    spec = {"path": "missing_labels.tif", "axes": "ZYX", "shape_zyx": list(raw.shape)}
    manifest = {"schema_version": 1, "episode_id": "test", "specimen_id": "test",
                "volume_id": "test_volume", "split": "development",
                "image": {**spec, "path": "image.tif"},
                "crop": {"z": [1, 9], "y": [2, 12], "x": [3, 19]},
                "anchor_z": 4, "prompts": "missing_prompts.json",
                "annotation": {**spec, "exhaustive": True}}
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"fake")
    monkeypatch.setattr(cube_discovery, "CubeSam2", SyntheticBackend)
    config = {"manifest": str(path), "output_dir": str(tmp_path / "run"),
              "backend": {"name": "sam2", "checkpoint": str(checkpoint)},
              "discovery": {"foreground_threshold": 60},
              "preprocessing": {"mode": "fixed", "lower": 0, "upper": 255},
              "cubes": {"size": [6, 8, 10], "overlap": [2, 2, 2],
                        "anchor_stride": 3, "min_overlap_voxels": 2, "match_iou": 0.3}}
    return config, raw


def test_end_to_end_multiaxis_discovery_preserves_ids_and_geometry(cube_case):
    config, raw = cube_case
    out = cube_discovery.run(config)
    labels = np.load(out / "predictions/instances.npy")
    truth = raw[1:9, 2:12, 3:19]
    np.testing.assert_array_equal(labels > 0, truth > 0)
    ids = []
    for value in (100, 200):
        actual = np.unique(labels[truth == value])
        assert len(actual) == 1 and actual[0] > 0
        ids.append(int(actual[0]))
    assert ids[0] != ids[1]
    assert SyntheticBackend.instances[-1].closed
    assert len(SyntheticBackend.instances[-1].shapes) >= 3
    np.testing.assert_array_equal(tifffile.imread(out / "predictions/instances.tif"), labels)
    meta = read_document(out / "predictions/metadata.json")
    assert meta["crop_bounds"] == {"z": [1, 9], "y": [2, 12], "x": [3, 19]}
    assert meta["source_shape_zyx"] == list(raw.shape)
    assert meta["decisions"]["new"] == 2 and meta["decisions"]["matched"] > 0
    assert len(read_document(out / "predictions/objects.json")["completed_cubes"]) == 8
    assert np.load(out / "predictions/coverage.npy").all()
    assert read_document(out / "run_status.json")["status"] == "completed"
    assert read_document(out / "metrics_3d.json")["status"] == "not_evaluated"
    assert not (out / "prompts_snapshot.json").exists()
    with ExitStack() as stack:
        comparison = load_comparison(
            stack, [("cubes", out / "predictions/instances.npy")],
            manifest=Path(config["manifest"]))
        np.testing.assert_array_equal(comparison.predictions[0][1], labels)
        assert comparison.crop == Crop((1, 9), (2, 12), (3, 19))
    with pytest.raises(FileExistsError):
        cube_discovery.run(config)


def test_incomplete_propagation_marks_run_failed_and_closes_backend(cube_case, monkeypatch):
    config, _ = cube_case

    def incomplete(self, frames, prompts, anchor, reverse):
        yield PredictionFrame(anchor, (1,), np.ones((1, *frames.shape[1:]), np.float32))

    monkeypatch.setattr(SyntheticBackend, "propagate", incomplete)
    with pytest.raises(RuntimeError, match="incomplète"):
        cube_discovery.run(config)
    out = Path(config["output_dir"])
    assert read_document(out / "run_status.json")["status"] == "failed"
    assert SyntheticBackend.instances[-1].closed
    assert not (out / "predictions/metadata.json").exists()


@pytest.mark.parametrize("axes", [("z",), ("x",), ("y", "x")])
def test_selected_axes_keep_the_source_grid(cube_case, axes):
    config, raw = cube_case
    config["cubes"]["axes"] = list(axes)
    out = cube_discovery.run(config)
    np.testing.assert_array_equal(np.load(out / "predictions/union.npy"),
                                  raw[1:9, 2:12, 3:19] > 0)


def test_empty_discovery_is_reported_without_inventing_objects(cube_case, monkeypatch, capsys):
    config, _ = cube_case

    def empty(self, rgb, raw):
        yield from ()

    monkeypatch.setattr(SyntheticBackend, "proposals", empty)
    out = cube_discovery.run(config)
    assert "Aucun objet découvert" in capsys.readouterr().out
    assert read_document(out / "run_status.json")["objects"] == 0
    assert not np.load(out / "predictions/instances.npy").any()
    assert np.load(out / "predictions/coverage.npy").all()


def test_limit_fails_explicitly_instead_of_silently_skipping_objects(cube_case):
    config, _ = cube_case
    config["cubes"]["max_candidates_per_cube"] = 1
    with pytest.raises(RuntimeError, match="max_candidates_per_cube"):
        cube_discovery.run(config)
    assert read_document(Path(config["output_dir"]) / "run_status.json")["status"] == "failed"


def test_multiaxis_majority_not_union(tmp_path, monkeypatch):
    region = Crop((0, 4), (0, 4), (0, 4))
    with ObjectMemory(tmp_path / "predictions", region, CubeOptions()) as memory:
        explorer = CubeExplorer(memory, SyntheticBackend(), IntensityWindow(0, 255), CubeOptions(), 60)
        common = np.zeros(region.shape, bool)
        common[1:3, 1:3, 1:3] = True
        single_axis_error = common.copy()
        single_axis_error[0, 0, 0] = True
        monkeypatch.setattr(explorer, "_track",
                            lambda raw, axis, anchor, seed: single_axis_error if axis == "z" else common)
        result = explorer._candidate(np.ones(region.shape), "z", 1, common[1])
        np.testing.assert_array_equal(result, common)


def test_almost_covered_seed_can_still_extend_an_object(tmp_path):
    region = Crop((0, 4), (0, 4), (0, 4))
    with ObjectMemory(tmp_path / "predictions", region, CubeOptions()) as memory:
        explorer = CubeExplorer(memory, SyntheticBackend(), IntensityWindow(0, 255), CubeOptions(), 60)
        mask = np.ones((4, 4), bool)
        labels = np.ones((4, 4), np.uint32)
        assert explorer._known_seed(mask, labels) == 1
        labels[0, 0] = 0
        assert explorer._known_seed(mask, labels) is None


@pytest.mark.parametrize("failure", ["shape", "ids", "nan", "dtype", "index", "duplicate"])
def test_invalid_propagation_is_rejected_and_generator_closed(tmp_path, failure):
    region = Crop((0, 3), (0, 4), (0, 4))
    backend = SyntheticBackend()
    closed = []

    def invalid(frames, prompts, anchor, reverse):
        index = 9 if failure == "index" else 0
        ids = (2,) if failure == "ids" else (1,)
        shape = (1, 2, 2) if failure == "shape" else (1, *frames.shape[1:])
        logits = np.ones(shape, np.uint8 if failure == "dtype" else np.float32)
        if failure == "nan":
            logits[:] = np.nan
        try:
            yield PredictionFrame(index, ids, logits)
            if failure == "duplicate":
                yield PredictionFrame(index, ids, logits)
        finally:
            closed.append(True)

    backend.propagate = invalid
    with ObjectMemory(tmp_path / "predictions", region, CubeOptions()) as memory:
        explorer = CubeExplorer(memory, backend, IntensityWindow(0, 255), CubeOptions(), 60)
        with pytest.raises(ValueError):
            explorer._track(np.full(region.shape, 100), "z", 0, np.ones((4, 4), bool))
    assert closed == [True]


@pytest.mark.parametrize("change,message", [
    ({"seed": -1}, "seed"), ({"cubes": {"max_cubes": 1}}, "max_cubes"),
    ({"crop": {"z": [0, 9], "y": [2, 12], "x": [3, 19]}}, "manifeste"),
    ({"export_tiff": "yes"}, "booléen"), ({"unknown": 1}, "inconnues"),
])
def test_plan_rejects_invalid_configuration(cube_case, change, message):
    config, _ = cube_case
    if "cubes" in change:
        config["cubes"].update(change["cubes"])
    else:
        config.update(change)
    with pytest.raises(ValueError, match=message):
        cube_discovery.plan(config)
    assert not Path(config["output_dir"]).exists()


def test_check_only_has_no_model_or_output_side_effects(cube_case, monkeypatch, capsys):
    config, _ = cube_case
    path = Path(config["manifest"]).parent / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    before = len(SyntheticBackend.instances)
    monkeypatch.setattr("sys.argv", ["cube_discovery", "--config", str(path), "--check-only"])
    cube_discovery.main()
    assert "8 cubes" in capsys.readouterr().out
    assert len(SyntheticBackend.instances) == before
    assert not Path(config["output_dir"]).exists()
