import numpy as np
import pytest
from funeria.propagation.surface import assd
from funeria.propagation.diagnostics import geometry


def test_assd_units_and_empty_cases():
    a = np.zeros((7, 8), bool)
    a[2, 3] = True
    b = np.zeros_like(a)
    b[3, 3] = True
    assert assd(a, b, (2., 1.))["assd"] == 2.
    assert assd(a, a)["assd"] == 0.
    assert assd(a, ~np.ones_like(a))["assd"] is None
    assert assd(a, b, max_voxels=1)["assd_status"] == "voxel_limit"
    valid = np.ones_like(a)
    valid[0, 0] = False
    assert assd(a, b, valid=valid)["assd_status"] == "partial_validity"


def test_geometry_empty_is_not_absence_and_shift():
    a = np.zeros((8, 9), bool)
    a[2:4, 3:5] = True
    b = np.roll(a, 2, axis=1)
    assert geometry(a, b)["centroid_displacement_pixels"] == pytest.approx(2.)
    assert geometry(a, b)["adjacent_iou"] == 0.
    assert geometry(a, np.zeros_like(a))["centroid_displacement_pixels"] is None


def test_instance_matching_distinguishes_recall_and_identity(temporal_scene):
    from funeria.contracts import PredictionFrame
    from funeria.io.manifest import load_episode
    from funeria.io.predictions import PredictionStore
    from funeria.propagation.config import normalize_protocol
    from funeria.propagation.instance_metrics import evaluate_instances
    root, cfg, _, labels = temporal_scene
    episode = load_episode(cfg["manifest"])
    destination = root / "swapped"
    cropped = labels[1:8, 2:14, 3:18]
    with PredictionStore(destination, cropped.shape, (7, 23)) as store:
        for z, raw in enumerate(cropped):
            masks = np.stack([raw == 23, raw == 7])
            store.write(PredictionFrame(z, (7, 23), np.where(masks, 10., -10.).astype(np.float32)))
        store.finish({"support_z": []})
    options = normalize_protocol({"persistent_instances": True})
    result = evaluate_instances(episode, destination, root, options)
    assert result["object_recall"] == 1
    assert result["false_positive_tracks"] == 0
    assert sum(o["identity_confusion_slices"] for o in result["objects"]) == 7
    options["persistent_instances"] = False
    assert evaluate_instances(episode, destination, root, options)["status"] == "not_evaluated"


def test_partial_validity_does_not_invent_small_z_extent(temporal_scene):
    import tifffile
    import yaml
    from funeria.io.json_utils import read_document
    from funeria.runner import run
    root, cfg, manifest, labels = temporal_scene
    valid = np.ones_like(labels, np.uint8)
    valid[5] = 0
    tifffile.imwrite(root / "valid.tif", valid, photometric="minisblack", metadata={"axes": "ZYX"})
    manifest["annotation"].update(exhaustive=False, validity={
        "path": "valid.tif", "axes": "ZYX", "shape_zyx": list(labels.shape)})
    (root / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    result = read_document(run(cfg) / "instance_metrics.json")
    assert result["small_object_recall"] is None
    assert result["small_object_status"] == "partial_validity"
    assert all(o["extent_censored_by_validity"] for o in result["gt_instances"])
