"""Doubles synthétiques : ces tests ne mesurent pas la qualité du réseau SAM2."""
from contextlib import ExitStack, contextmanager, nullcontext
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

    def reuse_features(self):
        return nullcontext()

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


def test_unified_cubes_preserve_native_masks_and_visits(cube_case, unified_campaign):
    pytest.importorskip("matplotlib")
    config, _ = cube_case
    original = cube_discovery.run(config)
    campaign = unified_campaign("cubes", config, cube_discovery.run)
    current = campaign / "000_case_000/run"
    for name in ("union.npy", "instances.npy", "coverage.npy"):
        np.testing.assert_array_equal(np.load(original / "predictions" / name),
                                      np.load(current / "predictions" / name))
    assert read_document(original / "cube_plan.json") == read_document(current / "cube_plan.json")
    assert (campaign / "report/run_000/viewer.html").is_file()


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


def test_cube_reuse_scopes_keep_stable_sources_and_close_after_failure(cube_case, monkeypatch):
    config, _ = cube_case
    scopes = []
    propagate = SyntheticBackend.propagate

    @contextmanager
    def scope(self):
        sources = {}
        scopes.append(sources)
        self.active_sources = sources
        try:
            yield
        finally:
            self.active_sources = None

    def track(self, frames, *args):
        sources = self.active_sources
        if frames.shape in sources:
            assert sources[frames.shape] is frames
        else:
            assert all(frames is not previous
                       for prior in scopes[:-1] for previous in prior.values())
            sources[frames.shape] = frames
        yield from propagate(self, frames, *args)

    monkeypatch.setattr(SyntheticBackend, "reuse_features", scope)
    monkeypatch.setattr(SyntheticBackend, "propagate", track)
    cube_discovery.run(config)
    assert len(scopes) == 8 and any(len(sources) == 3 for sources in scopes)
    assert SyntheticBackend.instances[-1].active_sources is None
    config["output_dir"] += "_failed_scope"

    def fail(self, frames, *args):
        assert self.active_sources is not None
        raise RuntimeError("tracking failure")
        yield

    monkeypatch.setattr(SyntheticBackend, "propagate", fail)
    with pytest.raises(RuntimeError, match="tracking failure"):
        cube_discovery.run(config)
    assert SyntheticBackend.instances[-1].active_sources is None
    assert SyntheticBackend.instances[-1].closed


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


def add_gt_support(config, raw, z=4, labels=None):
    path = Path(config["manifest"]).parent / "support.tif"
    tifffile.imwrite(path, raw, photometric="minisblack")
    config["initial_masks"] = {"path": str(path), "axes": "ZYX", "shape_zyx": list(raw.shape),
                               "z": z, "labels": labels or [100]}
    config["cubes"].update(discovery_period=2, discovery_origin_z=z)


def test_gt_support_and_global_periodic_discovery_with_xyz_vote(cube_case):
    import json
    config, raw = cube_case
    add_gt_support(config, raw)
    out = cube_discovery.run(config)
    truth = raw[1:9, 2:12, 3:19]
    labels = np.load(out / "predictions/instances.npy")
    np.testing.assert_array_equal(labels > 0, truth > 0)
    support = read_document(out / "gt_support.json")
    assert support["z"] == 4 and support["labels"] == [100] and support["oracle"]
    np.testing.assert_array_equal(np.load(out / "initial_masks.npy")[0], truth[3] == 100)
    assert read_document(out / "predictions/metadata.json")["oracle_initialization"]
    events = [json.loads(line) for line in (out / "predictions/observations.jsonl").read_text().splitlines()]
    assert any(e["source"]["kind"] == "gt_mask" for e in events)
    plan = read_document(out / "cube_plan.json")
    for event in events:
        if event["source"]["kind"] == "discovery":
            source = event["source"]
            cube = plan["cubes"][event["cube"]]["crop_bounds"]
            assert source["axis"] == "z"
            z = cube["z"][0] + source["anchor_local"]
            assert z != 4 and (z - 4) % 2 == 0
    assert len(SyntheticBackend.instances[-1].shapes) >= 3
    stats = read_document(out / "performance.json")
    assert stats["totals"]["propagated_frames"] > 0
    assert stats["propagated_frames_per_second"] > 0
    assert sum(c["candidates"] for c in stats["cubes"]) == stats["totals"]["candidates"]


@pytest.mark.parametrize("update,message", [
    ({"z": 0}, "crop"), ({"z": 8}, "premier etage"),
    ({"labels": [999]}, "absents"), ({"labels": [100, 100]}, "distincts"),
    ({"labels": [0]}, "positifs"), ({"shape_zyx": [1, 2, 3]}, "incompatibles"),
])
def test_invalid_gt_support_fails_before_model(cube_case, update, message):
    config, raw = cube_case
    add_gt_support(config, raw)
    config["initial_masks"].update(update)
    config["cubes"]["discovery_origin_z"] = config["initial_masks"]["z"]
    before = len(SyntheticBackend.instances)
    with pytest.raises(ValueError, match=message):
        cube_discovery.run(config)
    assert len(SyntheticBackend.instances) == before


def test_gt_exact_support_is_not_removed_by_intensity_threshold(cube_case):
    config, raw = cube_case
    # GT support is input, not an intensity-derived detection.
    add_gt_support(config, raw)
    config["discovery"]["foreground_threshold"] = 150
    out = cube_discovery.run(config)
    prediction = np.load(out / "predictions/instances.npy")
    support = raw[4, 2:12, 3:19] == 100
    assert (prediction[3][support] > 0).all()


def test_gt_cli_overrides_and_check_only(cube_case, monkeypatch, capsys):
    config, raw = cube_case
    add_gt_support(config, raw)
    path = Path(config["manifest"]).parent / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["cube_discovery", "--config", str(path), "--check-only",
                                   "--anchor-z", "4", "--discovery-period", "3",
                                   "--gt-labels", "100", "--grid-stride", "4",
                                   "--foreground-threshold", "80", "--pred-iou-thresh", "0.8"])
    cube_discovery.main()
    assert "Support GT (oracle)" in capsys.readouterr().out
    assert not Path(config["output_dir"]).exists()


def test_cached_rgb_preserves_default_masks_and_decisions(cube_case, monkeypatch):
    from funeria.cubes.geometry import CubeFrames
    config, _ = cube_case
    cached = cube_discovery.run(config)
    monkeypatch.setattr(CubeFrames, "__getitem__",
                        lambda self, index: self.window.rgb(self.planes[index]))
    monkeypatch.setattr(ObjectMemory, "plane_labels",
                        lambda self, cube, axis, anchor: oriented(self.labels(cube), axis)[anchor])
    config["output_dir"] += "_uncached"
    uncached = cube_discovery.run(config)
    for name in ("instances.npy", "coverage.npy", "union.npy"):
        np.testing.assert_array_equal(np.load(cached / "predictions" / name),
                                      np.load(uncached / "predictions" / name))
    assert (cached / "predictions/observations.jsonl").read_bytes() == (
        uncached / "predictions/observations.jsonl").read_bytes()


def test_gt_rejection_is_explicit_not_a_successful_initialization(cube_case, monkeypatch):
    config, raw = cube_case
    add_gt_support(config, raw)
    observe = ObjectMemory.observe

    def reject_gt(self, mask, cube, index, source, preferred_id=None):
        if source["kind"] == "gt_mask":
            self.record("insufficient_overlap", index, source=source)
            return None
        return observe(self, mask, cube, index, source, preferred_id)

    monkeypatch.setattr(ObjectMemory, "observe", reject_gt)
    with pytest.raises(RuntimeError, match="Support GT.*rejete"):
        cube_discovery.run(config)
    assert read_document(Path(config["output_dir"]) / "run_status.json")["status"] == "failed"


def test_prompt_coordinates_and_gt_viewer_toggle(cube_case):
    import re
    import json
    pytest.importorskip("matplotlib")
    from funeria.reports.build import build_report
    from funeria.backends.sam2_automatic import point_grid
    config, raw = cube_case
    add_gt_support(config, raw)
    config["discovery"]["grid_stride"] = 2
    out = cube_discovery.run(config)
    events = read_document(out / "cube_prompts.json")["events"]
    cubes = read_document(out / "cube_plan.json")["cubes"]
    assert {e["axis"] for e in events if e["kind"] == "mask_anchor"} == {"z", "y", "x"}
    for event in events:
        bounds = cubes[event["cube"]]["crop_bounds"]
        cube = Crop.from_dict(bounds)
        for z, y, x in event["points_zyx"]:
            assert raw[z, y, x] > 60
            assert all(getattr(cube, a)[0] <= v < getattr(cube, a)[1]
                       for a, v in zip("zyx", (z, y, x)))
        if event["kind"] == "discovery_point" and event["points_zyx"]:
            z = event["points_zyx"][0][0]
            plane = raw[z, slice(*cube.y), slice(*cube.x)]
            points = point_grid(plane.shape, 2)
            points = points[plane[points[:, 1], points[:, 0]] > 60]
            assert event["points_zyx"] == [[z, int(y) + cube.y[0], int(x) + cube.x[0]]
                                          for x, y in points]
    report = build_report(out, out.parent / "gt_report")
    assert "ORACLE" in report.read_text()
    assert "Aucune annotation ni prompt GT" not in report.read_text()
    viewer = (report.parent / "viewer.html").read_text()
    assert 'id="show-points"' in viewer and 'id="show-masks"' in viewer
    assert "pas un prompt point" in viewer and "ORACLE" in viewer
    payload = json.loads(re.search(r'id="viewer-data">(.*?)</script>', viewer).group(1))
    assert payload["promptsByZ"]
    assert all(0 <= p["x"] < 16 and 0 <= p["y"] < 10
               for points in payload["promptsByZ"].values() for p in points)


def test_first_z_only_initializes_first_slice_then_discovers_in_next_cube(cube_case, monkeypatch):
    config, raw = cube_case
    config["crop"] = {"z": [2, 9], "y": [2, 12], "x": [3, 19]}
    config["cubes"]["initialization"] = "first_z"
    episode, region, options, cubes = cube_discovery.plan(config)
    calls = []
    with ObjectMemory(Path(config["output_dir"]) / "predictions", region, options) as memory:
        explorer = CubeExplorer(memory, SyntheticBackend(), IntensityWindow(0, 255), options, 60)
        discover = explorer._discover

        def capture(rgb, plane, labels):
            calls.append(plane.copy())
            return discover(rgb, plane, labels)

        monkeypatch.setattr(explorer, "_discover", capture)
        with cube_discovery.TiffVolume(episode.image) as reader:
            explorer.process(reader, cubes[0], 0)
            assert len(calls) == 1
            np.testing.assert_array_equal(calls[0], raw[2, 2:10, 3:13])
            assert len(memory.objects) == 1
            explorer.process(reader, cubes[1], 1)
            assert len(calls) > 2
            assert len(memory.objects) == 2
            assert memory.objects[1]["cubes"] == [0, 1]
            assert memory.objects[2]["cubes"] == [1]


def test_cube_report_initial_tracking_and_new_ids_without_gt(cube_case):
    pytest.importorskip("matplotlib")
    from funeria.reports.build import build_report
    config, _ = cube_case
    config["crop"] = {"z": [2, 9], "y": [2, 12], "x": [3, 19]}
    config["cubes"]["initialization"] = "first_z"
    out = cube_discovery.run(config)
    before = {p: p.read_bytes() for p in (out / "predictions").iterdir()}
    report = build_report(out, out.parent / "report", slices=4)
    html = report.read_text()
    for expected in ("first_z", "Premier cube", "Nouveaux IDs dans les cubes suivants",
                     "IDs initiaux reobserves", "Nouveaux IDs reobserves", "Plan de decouverte", "Z=2",
                     "Pas de score de qualite", "Napari"):
        assert expected in html
    assert (report.parent / "slice_z2.png").is_file()
    assert len(list(report.parent.glob("slice_z*.png"))) == 4
    assert (report.parent / "cube_progress.png").is_file()
    assert (report.parent / "cube_presence.png").is_file()
    assert (report.parent / "viewer.html").is_file()
    assert len(list((report.parent / "viewer_assets").glob("image_*.png"))) == 7
    assert all(p.read_bytes() == data for p, data in before.items())
    assert read_document(report.parent / "report_status.json")["status"] == "completed"
    assert not (Path(config["manifest"]).parent / "missing_labels.tif").exists()


def test_cube_report_metrics_only_does_not_open_image_or_masks(cube_case):
    pytest.importorskip("matplotlib")
    from funeria.reports.build import build_report
    config, _ = cube_case
    out = cube_discovery.run(config)
    (out.parent / "image.tif").unlink()
    for name in ("instances", "union", "coverage"):
        (out / "predictions" / f"{name}.npy").unlink()
    report = build_report(out, out.parent / "report", metrics_only=True)
    assert "TIFF et masques non ouverts" in report.read_text()
    assert not list(report.parent.glob("slice_z*.png"))
    assert not (report.parent / "cube_presence.png").exists()
    assert not (report.parent / "viewer.html").exists()


def test_cube_report_empty_initial_cohort_cannot_claim_initial_tracking(cube_case):
    pytest.importorskip("matplotlib")
    from funeria.reports.build import build_report
    config, _ = cube_case
    config["cubes"]["initialization"] = "first_z"
    out = cube_discovery.run(config)
    report = build_report(out, out.parent / "report", metrics_only=True)
    html = report.read_text()
    assert "Aucune detection retenue dans le premier cube" in html
    assert "n&#x27;est pas mesurable pour ce run" in html


@pytest.mark.parametrize("broken", ["registry", "grid", "coverage", "instances"])
def test_cube_report_rejects_inconsistent_results(cube_case, broken):
    pytest.importorskip("matplotlib")
    from funeria.io.json_utils import write_json
    from funeria.reports.build import build_report
    config, _ = cube_case
    out = cube_discovery.run(config)
    if broken in ("registry", "grid"):
        path = out / "predictions" / ("objects.json" if broken == "registry" else "metadata.json")
        document = read_document(path)
        if broken == "registry":
            document["objects"].pop()
        else:
            document["crop_bounds"]["z"] = [0, 8]
        write_json(path, document)
    else:
        array = np.load(out / "predictions" / f"{broken}.npy", mmap_mode="r+")
        array[0, 0, 0] = 0 if broken == "coverage" else 999
        array.flush()
        array._mmap.close()
    with pytest.raises(ValueError):
        build_report(out, out.parent / "report", slices=3)
    assert read_document(out.parent / "report/report_status.json")["status"] == "failed"


def test_whole_first_layer_initialization_then_discovery_inside_first_slab(cube_case, monkeypatch):
    import json
    from funeria.cubes.geometry import initialization_count
    config, raw = cube_case
    config["crop"] = {"z": [2, 9], "y": [2, 12], "x": [3, 19]}
    config["cubes"]["initialization"] = "first_z_layer"
    episode, region, options, cubes = cube_discovery.plan(config)
    count = initialization_count(region, options)
    assert count == 4 and len(cubes) == 12
    calls = []
    with ObjectMemory(Path(config["output_dir"]) / "predictions", region, options) as memory:
        explorer = CubeExplorer(memory, SyntheticBackend(), IntensityWindow(0, 255), options, 60)
        discover = explorer._discover

        def capture(rgb, plane, labels):
            calls.append(plane.copy())
            return discover(rgb, plane, labels)

        monkeypatch.setattr(explorer, "_discover", capture)
        with cube_discovery.TiffVolume(episode.image) as reader:
            for index, cube in enumerate(cubes[:count]):
                explorer.process(reader, cube, index)
                assert len(calls) == index + 1
                np.testing.assert_array_equal(calls[-1], raw[2, slice(*cube.y), slice(*cube.x)])
            assert len(memory.objects) == 1
            assert np.all(memory.instances[3:6, 7:9, 10:15] == 0)
            for index, cube in enumerate(cubes[count:], count):
                explorer.process(reader, cube, index)
            assert len(memory.objects) == 2
            np.testing.assert_array_equal(memory.instances > 0, raw[2:9, 2:12, 3:19] > 0)
        events = [json.loads(line) for line in (memory.path / "observations.jsonl").read_text().splitlines()]
        births = [event for event in events if event["decision"] == "new"]
        assert [event["source"]["phase"] for event in births] == ["initialization", "exploration"]
        assert births[1]["cube"] < 2 * count
        assert births[1]["cube"] >= count
    config["cubes"]["max_cubes"] = 8
    with pytest.raises(ValueError, match="max_cubes"):
        cube_discovery.plan(config)


def test_first_layer_report_and_viewer_preserve_full_context_pixels_and_cohorts(cube_case):
    import json
    import re
    from PIL import Image
    pytest.importorskip("matplotlib")
    from funeria.reports.build import build_report
    config, raw = cube_case
    config["crop"] = {"z": [2, 9], "y": [2, 12], "x": [3, 19]}
    config["cubes"]["initialization"] = "first_z_layer"
    out = cube_discovery.run(config)
    report = build_report(out, out.parent / "report", slices=2)
    html = report.read_text()
    assert "IDs de la couche initiale" in html
    assert "Nouveaux IDs pendant l&#x27;exploration" in html
    viewer = (report.parent / "viewer.html").read_text()
    match = re.search(r'id="viewer-data">(.*?)</script>', viewer)
    assert match is not None
    data = json.loads(match.group(1))
    assert [frame["z"] for frame in data["frames"]] == list(range(2, 9))
    assert (data["height"], data["width"]) == raw.shape[1:]
    labels = np.load(out / "predictions/instances.npy")
    for local, frame in enumerate(data["frames"]):
        with Image.open(report.parent / frame["image"]) as image:
            np.testing.assert_array_equal(np.asarray(image), IntensityWindow(0, 255).rgb(raw[frame["z"]]))
        with Image.open(report.parent / frame["cohorts"]) as image:
            rgba = np.asarray(image)
            np.testing.assert_array_equal(rgba[..., 3] > 0, labels[local] > 0)
            assert np.all(rgba[labels[local] == 1, :3] == (48, 213, 135))
            assert np.all(rgba[labels[local] == 2, :3] == (255, 153, 38))
        expected = set(int(oid) for oid in np.unique(labels[local]) if oid)
        assert set(frame["initial"] + frame["new"]) == expected
