import json
import numpy as np
import pytest
from funeria.cube_eval import evaluate

tifffile = pytest.importorskip("tifffile")


def test_cube_eval_matches_best_label_and_excludes_support(tmp_path):
    gt = np.zeros((6, 5, 5), np.uint16)
    gt[1:4, 1:3, 1:3] = 7
    gt[4, 3:5, 3:5] = 9
    tifffile.imwrite(tmp_path / "gt.tif", gt)
    run = tmp_path / "run"
    (run / "predictions").mkdir(parents=True)
    instances = np.zeros((4, 5, 5), np.uint32)
    instances[0:3, 1:3, 1:3] = 1
    instances[2, 0, 0] = 1
    np.save(run / "predictions" / "instances.npy", instances)
    (run / "predictions" / "metadata.json").write_text(json.dumps(
        {"crop_bounds": {"z": [1, 5], "y": [0, 5], "x": [0, 5]}, "source_shape_zyx": [6, 5, 5]}))
    (run / "gt_support.json").write_text(json.dumps({"z": 1}))
    result = evaluate(run, str(tmp_path / "gt.tif"))
    row, = result["objects"]
    assert row["best_gt_label"] == 7 and row["voxels_on_unlabeled_gt"] == 1
    assert row["all"]["tp"] == 12 and row["all"]["fp"] == 1 and row["all"]["fn"] == 0
    assert row["off_support"]["tp"] == 8
    assert result["support_z_local"] == 0
    assert result["gt_labels_without_prediction"] == [9]
