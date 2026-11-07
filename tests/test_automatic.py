from contextlib import nullcontext
from html import unescape
from pathlib import Path
import numpy as np
import pytest
import tifffile
import yaml
from funeria import automatic
from funeria.backends.sam2_automatic import Sam2AutomaticBackend
from funeria.demo import create_demo
from funeria.io.automatic import UnionStore
from funeria.io.json_utils import read_document


class Predictor:
    def __init__(self, masks=()):
        self.masks = masks
        self.grids = []
        self.reset_count = 0

    def set_image(self, rgb):
        self.shape = rgb.shape[:2]

    def predict(self, *, point_coords, point_labels, multimask_output,
                return_logits, normalize_coords):
        assert point_labels.shape == point_coords.shape[:2]
        assert (point_labels == 1).all()
        assert not multimask_output and not return_logits and normalize_coords
        self.grids.append(point_coords[:, 0].copy())
        n = len(point_coords)
        masks = list(self.masks) or [np.zeros(self.shape, bool)]
        result = np.stack([masks[i % len(masks)] for i in range(n)])[:, None]
        return result, np.full((n, 1), 0.9), None

    def reset_predictor(self):
        self.reset_count += 1


@pytest.fixture
def backend_factory(monkeypatch):
    monkeypatch.setattr("funeria.backends.sam2_automatic.inference_context",
                        lambda *args: nullcontext())

    def build(predictor, **kwargs):
        return Sam2AutomaticBackend("unused", "unused", device="cpu",
                                    predictor=predictor, **kwargs)
    return build


def test_grid_stride_native_xy_and_roi(backend_factory):
    raw = np.zeros((6, 10), np.float32)
    raw[1, 1] = 61
    raw[3, 7] = 100
    raw[5, 9] = 60  # Seuil strict, comme la V1.
    predictor = Predictor()
    backend = backend_factory(predictor, grid_stride=2)
    union, stats = backend.segment(np.zeros((6, 10, 3), np.uint8), raw)
    np.testing.assert_array_equal(predictor.grids[0], [[1, 1], [7, 3]])
    assert stats["points"] == 2 and not union.any()
    assert predictor.reset_count == 1


def test_empty_roi_does_not_invoke_sam(backend_factory):
    predictor = Predictor()
    backend = backend_factory(predictor, grid_stride=2)
    union, stats = backend.segment(np.zeros((6, 8, 3), np.uint8), np.zeros((6, 8)))
    assert stats["points"] == stats["kept_masks"] == 0
    assert not union.any() and not predictor.grids


def test_readonly_cached_rgb_does_not_expose_immutable_storage_to_torch(backend_factory):
    rgb = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    rgb.setflags(write=False)
    predictor = Predictor([np.ones((4, 4), bool)])
    set_image = predictor.set_image

    def capture(image):
        assert image.flags.writeable
        assert not np.shares_memory(image, rgb)
        np.testing.assert_array_equal(image, rgb)
        set_image(image)

    predictor.set_image = capture
    backend = backend_factory(predictor, grid_stride=2, max_area_ratio=1)
    assert backend.segment(rgb, np.full((4, 4), 100))[0].all()
    assert not rgb.flags.writeable


def test_new_objects_discovered_without_anchor(backend_factory):
    predictor = Predictor()
    backend = backend_factory(predictor, grid_stride=2, max_area_ratio=1)
    for x, y in ((1, 1), (7, 3)):
        raw = np.zeros((6, 10))
        raw[y, x] = 100
        predictor.masks = [raw > 0]
        union, stats = backend.segment(np.zeros((6, 10, 3), np.uint8), raw)
        assert union[y, x] and union.sum() == 1 and stats["kept_masks"] == 1
    assert len(predictor.grids) == 2 and predictor.reset_count == 2


def test_proposals_keep_individual_masks_without_changing_segment(backend_factory):
    first = np.zeros((4, 4), bool)
    first[:2, :2] = True
    second = ~first
    predictor = Predictor([first, second])
    backend = backend_factory(predictor, grid_stride=2, max_area_ratio=1)
    raw = np.full((4, 4), 100)
    rgb = np.zeros((4, 4, 3), np.uint8)
    proposals = list(backend.proposals(rgb, raw))
    assert len(proposals) == 4 and all(score == 0.9 for _, score in proposals)
    union, stats = backend.segment(rgb, raw)
    np.testing.assert_array_equal(union, np.logical_or.reduce([mask for mask, _ in proposals]))
    assert stats["kept_masks"] == 4 and predictor.reset_count == 2
    stream = backend.proposals(rgb, raw)
    next(stream)
    stream.close()
    assert predictor.reset_count == 3


def test_masks_clipped_before_area_filter_and_union(backend_factory):
    raw = np.zeros((10, 10))
    raw[1:3, 1:3] = 100
    raw[7, 7] = 100
    large = np.ones_like(raw, dtype=bool)
    tiny = np.zeros_like(large)
    tiny[7, 7] = True
    predictor = Predictor([large, tiny])
    backend = backend_factory(predictor, grid_stride=2, min_area=2, max_area_ratio=0.05)
    union, stats = backend.segment(np.zeros((10, 10, 3), np.uint8), raw)
    assert stats["kept_masks"] == 1 and union.sum() == 5
    backend.max_area_ratio = 0.04
    assert not backend.segment(np.zeros((10, 10, 3), np.uint8), raw)[0].any()


@pytest.mark.parametrize("kwargs", [
    {"grid_stride": 0}, {"points_per_batch": True}, {"min_area": -1},
    {"max_area_ratio": 0}, {"pred_iou_thresh": 1.1},
    {"pred_iou_thresh": float("nan")}, {"foreground_threshold": float("inf")},
    {"precision": "bfloat16"}, {"device": "invalid"},
])
def test_reject_invalid_settings(kwargs):
    settings = {"device": "cpu", **kwargs}
    with pytest.raises(ValueError):
        Sam2AutomaticBackend("unused", "unused", predictor=Predictor(), **settings)


def test_invalid_output_and_input_are_errors(backend_factory):
    predictor = Predictor([np.ones((3, 4), np.uint8)])
    backend = backend_factory(predictor, grid_stride=2)
    with pytest.raises(ValueError, match="natif"):
        backend.segment(np.zeros((4, 4, 3), np.uint8), np.full((4, 4), 100))
    assert predictor.reset_count == 1
    with pytest.raises(ValueError, match="RGB8"):
        backend.segment(np.zeros((4, 4, 3)), np.ones((4, 4)))
    with pytest.raises(ValueError, match="finie"):
        backend.segment(np.zeros((4, 4, 3), np.uint8), np.full((4, 4), np.nan))


def test_confidence_batching_and_binary_contract(backend_factory):
    predictor = Predictor()
    backend = backend_factory(predictor, grid_stride=2, points_per_batch=3, max_area_ratio=1)
    raw = np.full((4, 4), 100)
    rgb = np.zeros((4, 4, 3), np.uint8)
    original = predictor.predict

    def predict(**kwargs):
        masks, scores, _ = original(**kwargs)
        masks[:] = 1
        scores[:] = 0.75  # Seuil strict.
        return masks, scores, None

    predictor.predict = predict
    union, stats = backend.segment(rgb, raw)
    assert not union.any() and stats["proposals"] == 0
    assert [len(p) for p in predictor.grids] == [3, 1]

    def invalid(**kwargs):
        return np.full((1, 4, 4), 0.3), np.array([0.9]), None

    predictor.predict = invalid
    backend.batch_size = 1
    with pytest.raises(ValueError, match="binaires"):
        backend.segment(rgb, raw)
    assert predictor.reset_count == 2


def test_missing_checkpoint_is_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint"):
        Sam2AutomaticBackend(str(tmp_path / "missing"), "unused")


def test_union_store_completion_and_tiff(tmp_path):
    path = tmp_path / "predictions"
    with UnionStore(path, (2, 3, 4)) as store:
        store.write(0, np.ones((3, 4), bool))
        with pytest.raises(ValueError):
            store.write(0, np.ones((3, 4), bool))
        with pytest.raises(RuntimeError, match="incomplètes"):
            store.finish({})
        assert not (path / "metadata.json").exists()
        store.write(1, np.zeros((3, 4), bool))
        store.finish({"volume_id": "test"})
    np.testing.assert_array_equal(tifffile.imread(path / "union.tif"),
                                  np.load(path / "union.npy"))
    assert read_document(path / "metadata.json")["tracked_instances"] is False
    with pytest.raises(FileExistsError):
        UnionStore(path, (2, 3, 4))


@pytest.fixture
def auto_case(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    manifest = create_demo(tmp_path / "demo")
    # La découverte ne doit ouvrir aucun prompt ni aucune annotation.
    (manifest.parent / "prompts.json").unlink()
    (manifest.parent / "labels.tif").unlink()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"fake")

    class FakeBackend:
        def __init__(self, **args):
            self.closed = False
        def describe(self):
            return {"name": "fake"}
        def segment(self, rgb, raw):
            mask = raw > 700
            return mask, dict(points=2, proposals=2, kept_masks=2,
                              foreground_pixels=int(mask.sum()), roi_pixels=int(mask.sum()))
        def close(self):
            self.closed = True

    monkeypatch.setattr(automatic, "Sam2AutomaticBackend", FakeBackend)
    return {"manifest": str(manifest), "output_dir": str(tmp_path / "run"),
            "backend": {"name": "sam2_automatic", "checkpoint": str(checkpoint)},
            "preprocessing": {"mode": "fixed", "lower": 0, "upper": 1000},
            "max_frames": 20, "z_bounds": [7, 10]}


def test_automatic_runner_no_prompts_annotations_and_crop(auto_case):
    out = automatic.run(auto_case)
    assert read_document(out / "run_status.json")["status"] == "completed"
    meta = read_document(out / "predictions/metadata.json")
    assert meta["crop_bounds"] == {"z": [7, 10], "y": [4, 60], "x": [6, 90]}
    assert np.load(out / "predictions/union.npy").shape == (3, 56, 84)
    assert not (out / "predictions/instances.npy").exists()
    assert read_document(out / "metrics_3d.json")["status"] == "not_evaluated"
    assert len((out / "discovery_slices.csv").read_text().splitlines()) == 4
    with pytest.raises(FileExistsError):
        automatic.run(auto_case)


def test_unified_automatic_preserves_union_and_reports_without_reading_gt(auto_case, unified_campaign):
    pytest.importorskip("matplotlib")
    original = automatic.run(auto_case)
    campaign = unified_campaign("automatic", auto_case, automatic.run)
    current = campaign / "000_case_000/run"
    np.testing.assert_array_equal(np.load(original / "predictions/union.npy"),
                                  np.load(current / "predictions/union.npy"))
    assert read_document(original / "predictions/metadata.json") == read_document(
        current / "predictions/metadata.json")
    detail = campaign / "report/run_000/index.html"
    assert "aucun suivi d'identites 3D" in unescape(detail.read_text())
    assert len(list(detail.parent.glob("slice_z*.png"))) == 2
    assert not (detail.parent / "viewer.html").exists()


def test_failure_not_marked_complete(auto_case, monkeypatch):
    def fail(self, rgb, raw):
        raise RuntimeError("model failed")
    monkeypatch.setattr(automatic.Sam2AutomaticBackend, "segment", fail)
    with pytest.raises(RuntimeError, match="model failed"):
        automatic.run(auto_case)
    out = Path(auto_case["output_dir"])
    assert read_document(out / "run_status.json")["status"] == "failed"
    assert not (out / "predictions/metadata.json").exists()


@pytest.mark.parametrize("update", [
    {"unknown": True}, {"max_frames": 2}, {"z_bounds": [0, 10]}, {"z_bounds": [10, 7]},
    {"backend": {"name": "sam2"}}, {"seed": -1},
])
def test_runner_rejects_invalid_config(auto_case, update):
    with pytest.raises(ValueError):
        automatic.run({**auto_case, **update})


def test_cli_forwards_overrides(auto_case, tmp_path, monkeypatch):
    config = tmp_path / "auto.yaml"
    config.write_text(yaml.safe_dump(auto_case))
    seen = []
    monkeypatch.setattr(automatic, "run", lambda cfg: seen.append(cfg) or tmp_path)
    monkeypatch.setattr("sys.argv", ["automatic", "--config", str(config), "--z", "8", "9",
                                   "--device", "cpu", "--output", "new"])
    automatic.main()
    assert seen[0]["z_bounds"] == [8, 9]
    assert seen[0]["backend"]["device"] == "cpu"
    assert seen[0]["output_dir"] == "new"
