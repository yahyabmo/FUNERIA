import json
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("skimage")
from funeria.geometry import Crop
from funeria.io.json_utils import read_document, write_json
from funeria.proposer import run_stride, scale_report
from funeria.proposer.stride_monitor import measured_run


def test_continuity_spans_gaps_and_empty_volume():
    labels = np.zeros((64, 4, 4), np.uint32)
    labels[:, 0, 0] = 100000
    labels[[2, 3, 10], 1, 1] = 2
    labels[20, 2, 2] = 3
    result = scale_report.continuity(labels, reach=8)
    assert result["objects"] == 3
    assert result["objects_on_multiple_planes"] == 2
    assert result["objects_longer_than_one_window"] == 1
    assert result["objects_with_z_gaps"] == 1 and result["max_z_gap"] == 6
    assert result["foreground_voxels"] == 68 and result["max_z_span"] == 64
    assert result["nonempty_planes"] == list(range(64))
    empty = scale_report.continuity(np.zeros((3, 4, 4), np.uint32), reach=8)
    assert empty["objects"] == 0 and empty["median_z_span"] is None
    assert empty["nonempty_planes"] == []


@pytest.mark.parametrize("fail", [False, True])
def test_measured_run_persists_resources_and_reraises_errors(tmp_path, fail):
    def run():
        with measured_run(tmp_path, {"device": "cpu"}) as progress:
            assert read_document(tmp_path / "run_status.json")["status"] == "running"
            progress({"phase": "sam2", "completed_groups": 1})
            if fail:
                raise ValueError("test failure")

    if fail:
        with pytest.raises(ValueError, match="test failure"):
            run()
    else:
        run()
    status = read_document(tmp_path / "run_status.json")
    assert status["status"] == ("failed" if fail else "completed")
    assert read_document(tmp_path / "parameters.json") == {"device": "cpu"}
    assert read_document(tmp_path / "resources.json")["peak_rss_sampled_bytes"] > 0
    progress = read_document(tmp_path / "progress.json")
    assert progress["completed_groups"] == 1 and progress["rss_bytes"] > 0


def test_full_cli_profiles_and_reports_without_changing_region_registry(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_stride, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(run_stride, "load_backend", lambda *a: SimpleNamespace(
        close=lambda: calls.append("closed")))
    monkeypatch.setattr(run_stride, "run_region",
                        lambda args, name, crop, backend, log, progress: calls.append(
                            (name, crop.shape, args.unet_batch)))
    monkeypatch.setattr(scale_report, "write_report",
                        lambda folder, with_gt: calls.append((folder, with_gt)))
    run_stride.main(["--full", "--unet-batch", "2", "--device", "cpu"])
    assert calls == [("FULL640", (640, 640, 640), 2), "closed",
                     (tmp_path / "FULL640/unet_p8_box", True)]
    assert "FULL640" not in run_stride.REGIONS
    status = tmp_path / "FULL640/unet_p8_box/run_status.json"
    assert read_document(status)["status"] == "completed"
    assert read_document(status.with_name("progress.json"))["phase"] == "completed"


@pytest.mark.parametrize("argv", [
    ["--step", "0"], ["--reach", "0"], ["--group-size", "-1"], ["--unet-batch", "0"],
    ["--full", "--crop", "0:8,0:8,0:8"], ["--full", "--region", "R2"],
])
def test_invalid_scale_options_are_rejected_before_backend_loading(tmp_path, monkeypatch, argv):
    monkeypatch.setattr(run_stride, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(run_stride, "load_backend", lambda *a: pytest.fail("backend loaded"))
    with pytest.raises(SystemExit):
        run_stride.main(argv)


def test_crop_skips_gt_and_uses_requested_unet_batch(tmp_path, monkeypatch):
    crop = Crop((0, 8), (0, 16), (0, 16))
    image = np.zeros(crop.shape, np.float32)
    calls = []
    region = SimpleNamespace(image=image, frames=None, close=lambda: calls.append("closed"))
    def load_region(resolution, requested_crop, with_labels):
        assert not with_labels and requested_crop == crop
        return region
    def predict(model, image, crop, **kwargs):
        assert kwargs["batch"] == 2 and kwargs["zs"] == [4]
        return np.zeros((2, 1, 16, 16), np.float32)
    monkeypatch.setattr(run_stride, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(run_stride, "load_region", load_region)
    monkeypatch.setattr(run_stride, "volumes", lambda: (image, None))
    monkeypatch.setattr(run_stride.unet, "load", lambda *a: None)
    monkeypatch.setattr(run_stride.unet, "predict_region", predict)
    args = SimpleNamespace(no_eval=False, step=8, reach=None, unet="", device="cpu",
                           unet_batch=2, fg_threshold=0.5, core_threshold=0.4,
                           min_seed=10, min_area=50, merge_contact=0.15, prompt="box",
                           merge_iou=0.5, merge_contain=0.8, group_size=24, no_figure=True,
                           cannot_gap=None, save_tracks=False)
    run_stride.run_region(args, "crop_test", crop, None, lambda *a: None)
    assert calls == ["closed"]
    folder = tmp_path / "crop_test/unet_p8_box"
    assert np.load(folder / "labels.npy").shape == crop.shape
    assert read_document(folder / "result.json")["key_indices"] == [4]


def test_scale_report_is_bounded_and_can_skip_gt(tmp_path, monkeypatch):
    shape = (8, 12, 12)
    labels = np.ones(shape, np.uint32)
    np.save(tmp_path / "labels.npy", labels)
    write_json(tmp_path / "result.json", {"reach": 2, "key_indices": [2, 6],
                                         "crop_zyx": [[0, s] for s in shape]})
    monkeypatch.setattr(scale_report, "SHAPE", shape)
    monkeypatch.setattr(scale_report, "volumes", lambda: pytest.fail("GT loaded"))
    result = read_document(scale_report.write_report(tmp_path, with_gt=False))
    assert result["continuity"]["objects_longer_than_one_window"] == 1
    assert "heldout_regions" not in result
    monkeypatch.setattr(scale_report, "SHAPE", (640, 640, 640))
    with pytest.raises(ValueError, match="exactement"):
        scale_report.write_report(tmp_path, with_gt=False)


@pytest.mark.parametrize("keys", [[2, 6], list(range(8))])
def test_heldout_report_distinguishes_unprompted_planes(monkeypatch, keys):
    labels = np.zeros((8, 24, 24), np.uint16)
    labels[:, 5:19, 5:19] = 1
    monkeypatch.setattr(scale_report, "REGIONS", {"test": Crop((0, 8), (0, 24), (0, 24))})
    scores = scale_report.heldout_scores(labels, keys, labels)["test"]
    assert scores["all_slices"]["dice"] == 1
    if len(keys) == 8:
        assert scores["holdout_slices"] is None
    else:
        assert scores["holdout_slices"]["dice"] == 1
        assert set(scores["dice_by_distance_to_key"]) == {"0", "1", "2"}
    json.dumps(scores, allow_nan=False)
