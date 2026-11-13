import json
import numpy as np
import pytest

from funeria.geometry import Crop
from funeria.proposer import figures_stride
from funeria.proposer.figures_stride import caption, pick_slices


def test_pick_slices():
    keys = [4, 12, 20]
    assert pick_slices(keys, 24) == (12, 8)                    # la plus centrale / la plus éloignée
    assert pick_slices(keys, 24, z_key=19, z_other=16) == (20, 16)
    assert pick_slices(keys, 24, z_other=12)[1] in (11, 13)    # jamais une coupe clé


def test_caption():
    assert caption({"pred_ids": 7}) == "7 objets"
    info = {"pred_ids": 7, "found_large_iou50": 3, "gt_large_objects": 9, "all_slices": {"dice": 0.5}}
    assert caption(info) == "7 objets | os GT retrouvés 3/9 | Dice fg 0.50"


def test_stride_figure_from_saved_runs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("torch")        # `figures` (colorize) importe le module de campagne
    crop, n, size = Crop((10, 34), (4, 36), (4, 36)), 24, 32
    rng = np.random.default_rng(0)
    gt = np.zeros((40, 40, 40), np.uint16)
    gt[10:34, 8:20, 8:30] = 1
    monkeypatch.setattr(figures_stride, "OUT_ROOT", tmp_path)
    monkeypatch.setitem(figures_stride.REGIONS, "RX", crop)
    monkeypatch.setattr(figures_stride, "volumes",
                        lambda: (rng.uniform(0, 235, (40, 40, 40)).astype(np.float32), gt))
    labels = np.zeros((n, size, size), np.uint16)
    labels[:, 4:16, 4:26] = 1
    runs = {"unet_p8_box": ({"step": 8, "prompt": "box", "pred_ids": 1, "found_large_iou50": 1,
                             "gt_large_objects": 1, "all_slices": {"dice": 0.8}}, labels),
            "unet_p8_box_sans_fusion": ({"pred_ids": 2}, labels * 2),
            "unet3d_reference": ({"pred_ids": 1}, labels)}
    for cfg, (info, array) in runs.items():
        (tmp_path / "RX" / cfg).mkdir(parents=True)
        np.save(tmp_path / "RX" / cfg / "labels.npy", array)
        (tmp_path / "RX" / cfg / "result.json").write_text(json.dumps(info))
    cands = [{"id": i, "z": z, "box": [4, 4, 14, 16], "point": [8 + 6 * i, 9], "group": 1}
             for i, z in ((1, 12), (2, 12), (3, 4), (4, 20))]
    report = {"candidates": cands, "groups": {"1": [1, 2, 3, 4]}, "contacts": [[1, 2, 0.5]]}
    (tmp_path / "RX" / "unet_p8_box" / "fusion.json").write_text(json.dumps(report))
    path = figures_stride.stride_figure("RX", "unet_p8_box", z_other=10 + 8)
    assert path == tmp_path / "figures" / "RX_unet_p8_box_pipeline.png"
    assert path.stat().st_size > 1000
