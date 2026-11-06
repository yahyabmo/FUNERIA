"""Synthetic correctness checks, not a measure of SAM2 segmentation quality."""
from pathlib import Path
import json
import numpy as np
import pytest
import tifffile
import yaml
from funeria import rapid_discovery
from funeria.contracts import PredictionFrame
from funeria.discovery_stream import DiscoverySchedule, select_proposals
from funeria.io.instance_stream import InstanceStreamStore
from funeria.io.json_utils import read_document


class Session:
    def __init__(self, frames):
        self.frames, self.values = frames, {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def add(self, prompt):
        raw = self.frames.reader.plane(prompt.z + self.frames.crop.z[0], self.frames.crop)
        self.values[prompt.object_id] = raw[prompt.mask][0]

    def segment(self, start, end):
        for index in range(start, end + 1):
            raw = self.frames.reader.plane(index + self.frames.crop.z[0], self.frames.crop)
            logits = np.stack([np.where(raw == value, 1., -1.) for value in self.values.values()])
            yield PredictionFrame(index, tuple(self.values), logits.astype(np.float32))


class Synthetic:
    instances = []

    def __init__(self, *args):
        self.video = self
        self.closed, self.sessions = False, 0
        self.instances.append(self)

    def session(self, frames):
        self.sessions += 1
        return Session(frames)

    def proposals(self, rgb, raw):
        for value in np.unique(raw):
            if value > 60:
                yield raw == value, float(.7 + value / 1000)
                yield raw == value, .75

    def describe(self):
        return {"name": "synthetic_not_sam"}

    def close(self):
        self.closed = True


@pytest.fixture
def rapid_case(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    raw = np.zeros((8, 16, 20), np.uint16)
    raw[1:7, 3:7, 3:7] = 100
    raw[4:8, 9:13, 13:18] = 200
    raw[4:8, 3:5, 12:16] = 180
    tifffile.imwrite(tmp_path / "image.tif", raw, photometric="minisblack")
    manifest = {"schema_version": 1, "episode_id": "demo", "specimen_id": "demo",
                "volume_id": "demo", "split": "development",
                "image": {"path": "image.tif", "axes": "ZYX", "shape_zyx": list(raw.shape)},
                "crop": {"z": [0, 8], "y": [0, 16], "x": [0, 20]},
                "anchor_z": 1, "prompts": "missing_prompts.json", "annotation": None}
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    (tmp_path / "checkpoint").write_bytes(b"synthetic")
    monkeypatch.setattr(rapid_discovery, "CubeSam2", Synthetic)
    config = {"manifest": str(tmp_path / "manifest.yaml"), "output_dir": str(tmp_path / "run"),
              "crop": {"z": [1, 8], "y": [0, 16], "x": [0, 20]},
              "backend": {"name": "sam2", "checkpoint": str(tmp_path / "checkpoint")},
              "discovery": {"foreground_threshold": 60},
              "preprocessing": {"mode": "fixed", "lower": 0, "upper": 255},
              "schedule": {"anchors": [1, 4, 6], "max_new_per_anchor": 1, "max_objects": 2}}
    return config, raw


def test_unified_rapid_preserves_masks_discoveries_and_interactive_report(rapid_case, unified_campaign):
    pytest.importorskip("matplotlib")
    config, _ = rapid_case
    original = rapid_discovery.run(config)
    campaign = unified_campaign("rapid", config, rapid_discovery.run)
    current = campaign / "000_case_000/run"
    for name in ("union.npy", "instances.npy", "coverage.npy"):
        np.testing.assert_array_equal(np.load(original / "predictions" / name),
                                      np.load(current / "predictions" / name))
    assert read_document(original / "objects.json") == read_document(current / "objects.json")
    assert (campaign / "report/run_000/viewer.html").is_file()


def test_shared_session_late_discovery_explicit_caps_and_native_outputs(rapid_case):
    config, raw = rapid_case
    out = rapid_discovery.run(config)
    labels = np.load(out / "predictions/instances.npy")
    np.testing.assert_array_equal(labels == 1, raw[1:] == 100)
    np.testing.assert_array_equal(labels == 2, raw[1:] == 200)
    assert np.all(labels[raw[1:] == 180] == 0)
    np.testing.assert_array_equal(tifffile.imread(out / "predictions/instances.tif"), labels)
    assert np.load(out / "predictions/coverage.npy").all()
    events = [json.loads(line) for line in (out / "discovery.jsonl").read_text().splitlines()]
    assert [event["selected"] for event in events] == [1, 1, 0]
    assert [event["budget_omitted"] for event in events] == [0, 1, 1]
    assert all(e["offered"] == e["known_overlap_rejected"] + e["deduplicated"] +
               e["selected"] + e["budget_omitted"] for e in events)
    meta = read_document(out / "predictions/metadata.json")
    assert meta["birth_z"] == {"1": 1, "2": 4}
    assert meta["object_ids"] == [1, 2] and not meta["exhaustive_discovery"]
    assert meta["source_shape_zyx"] == list(raw.shape)
    assert read_document(out / "metrics_3d.json")["status"] == "not_evaluated"
    assert Synthetic.instances[-1].sessions == 1 and Synthetic.instances[-1].closed
    assert (out / "seeds/z1.npz").is_file() and (out / "seeds/z4.npz").is_file()
    assert not (out / "seeds/z6.npz").exists()
    with pytest.raises(FileExistsError):
        rapid_discovery.run(config)


def test_empty_initial_layer_then_real_late_initialization(rapid_case):
    config, raw = rapid_case
    config["crop"]["z"] = [0, 8]
    config["schedule"]["anchors"] = [0, 4]
    out = rapid_discovery.run(config)
    meta = read_document(out / "predictions/metadata.json")
    assert meta["birth_z"] == {"1": 4}
    labels = np.load(out / "predictions/instances.npy")
    assert not labels[:4].any()
    np.testing.assert_array_equal(labels[4:] > 0, raw[4:] == 200)


def test_no_detection_is_explicit_and_still_has_valid_empty_outputs(rapid_case, monkeypatch, capsys):
    config, _ = rapid_case
    monkeypatch.setattr(Synthetic, "proposals", lambda *args: (value for value in ()))
    out = rapid_discovery.run(config)
    assert "Aucun objet initialise" in capsys.readouterr().out
    assert not np.load(out / "predictions/instances.npy").any()
    assert read_document(out / "predictions/metadata.json")["birth_z"] == {}


def test_nonfinite_unprompted_plane_is_not_silently_treated_as_background(rapid_case, monkeypatch):
    config, raw = rapid_case
    image = raw.astype(np.float32)
    image[2, 0, 0] = np.nan
    tifffile.imwrite(Path(config["manifest"]).parent / "image.tif", image, photometric="minisblack")
    monkeypatch.setattr(Synthetic, "proposals", lambda *args: (value for value in ()))
    with pytest.raises(ValueError, match="NaN/Inf"):
        rapid_discovery.run(config)


def test_invalid_stream_fails_instead_of_exporting_success(rapid_case, monkeypatch):
    config, _ = rapid_case

    def incomplete(self, start, end):
        yield PredictionFrame(start, tuple(self.values), np.zeros((len(self.values), 16, 20), np.float32))

    monkeypatch.setattr(Session, "segment", incomplete)
    with pytest.raises(RuntimeError, match="incomplete"):
        rapid_discovery.run(config)
    out = Path(config["output_dir"])
    assert read_document(out / "run_status.json")["status"] == "failed"
    assert not (out / "predictions/metadata.json").exists()
    assert Synthetic.instances[-1].closed


@pytest.mark.parametrize("settings", [
    {"anchors": []}, {"anchors": [2, 1]}, {"anchors": [1, 1]}, {"anchors": [True]},
    {"anchors": [1], "max_objects": 0}, {"anchors": [1], "max_new_per_anchor": 65},
    {"anchors": [1], "known_overlap": 0}, {"anchors": [1], "duplicate_overlap": float("nan")},
])
def test_invalid_schedules_are_rejected(settings):
    with pytest.raises(ValueError):
        DiscoverySchedule(**settings)


def test_invalid_mask_fails_and_closes_proposals():
    closed = []

    def proposals():
        try:
            yield np.ones((2, 3), np.float32), .9
        finally:
            closed.append(True)

    with pytest.raises(ValueError, match="Proposition"):
        select_proposals(proposals(), (2, 3), np.zeros((2, 3), bool), DiscoverySchedule((0,)), 0)
    assert closed == [True]


def test_instance_stream_tie_break_and_persistent_ids(tmp_path):
    with InstanceStreamStore(tmp_path / "predictions", (2, 2, 3)) as store:
        store.write(PredictionFrame(0, (23, 7), np.ones((2, 2, 3), np.float32)))
        assert (store.instances[0] == 7).all()
        with pytest.raises(ValueError):
            store.write(PredictionFrame(1, (7,), np.ones((1, 2, 3), np.float32)))
        with pytest.raises(RuntimeError, match="incomplete"):
            store.finish({"birth_z": {"7": 0, "23": 0}})


def test_rapid_html_is_offline_and_preserves_predictions(rapid_case):
    pytest.importorskip("matplotlib")
    from funeria.reports.build import build_report
    config, _ = rapid_case
    out = rapid_discovery.run(config)
    before = np.load(out / "predictions/instances.npy").copy()
    report = build_report(out, out.parent / "report", slices=3)
    html = report.read_text()
    assert "NOUVEAU PROTOCOLE" in html and "Omissions budget" in html
    assert "aucune annotation ni prompt GT" in html
    assert (report.parent / "viewer.html").is_file()
    assert len(list((report.parent / "viewer_assets").glob("image_*.png"))) == 7
    np.testing.assert_array_equal(np.load(out / "predictions/instances.npy"), before)
    (out.parent / "image.tif").unlink()
    minimal = build_report(out, out.parent / "minimal", metrics_only=True)
    assert "TIFF et masques non ouverts" in minimal.read_text()
