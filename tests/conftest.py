from pathlib import Path
import pytest
from funeria.demo import create_demo
from funeria.io.json_utils import read_document


@pytest.fixture
def demo(tmp_path):
    manifest = create_demo(tmp_path / "data")
    root = Path(__file__).resolve().parents[1]
    cfg = read_document(root / "configs/demo.yaml")
    cfg["manifest"] = str(manifest)
    cfg["output_dir"] = str(tmp_path / "run")
    return manifest, cfg


@pytest.fixture
def unified_campaign(tmp_path, monkeypatch):
    import yaml
    from funeria.experiments.campaign import run_campaign
    from funeria.experiments.config import normalize
    from funeria.experiments.variants import expand

    def launch(workflow, engine, runner):
        path = tmp_path / "native_engine.yaml"
        path.write_text(yaml.safe_dump(engine))
        cfg = normalize({"workflow": workflow, "engine_config": str(path),
                         "output": {"root": str(tmp_path / "campaigns")},
                         "report": {"enabled": True, "slices": 2}})
        monkeypatch.setattr("funeria.experiments.campaign.run_inference",
                            lambda directory, cwd: runner(read_document(directory / "inputs/config.yaml")))
        return run_campaign(expand(cfg), tmp_path)

    return launch


@pytest.fixture
def temporal_scene(tmp_path):
    import numpy as np
    import tifffile
    import yaml
    from funeria.io.json_utils import write_json
    root = tmp_path / "temporal"
    root.mkdir()
    labels = np.zeros((9, 16, 20), np.uint16)
    labels[1:4, 4:7, 5:8] = 7
    labels[6:7, 4:7, 5:8] = 7
    labels[4:7, 9:12, 11:15] = 23
    image = np.where(labels, 255, 0).astype(np.uint8)
    for name, array in (("image", image), ("labels", labels)):
        tifffile.imwrite(root / f"{name}.tif", array, photometric="minisblack", metadata={"axes": "ZYX"})
    manifest = {"schema_version": 1, "episode_id": "temporal", "volume_id": "synthetic-1",
                "specimen_id": "synthetic", "split": "test",
                "image": {"path": "image.tif", "axes": "ZYX", "shape_zyx": list(labels.shape)},
                "crop": {"z": [1, 8], "y": [2, 14], "x": [3, 18]}, "anchor_z": 2,
                "prompts": "prompts.json", "spacing_zyx": [2., 1., 1.], "unit": "mm",
                "annotation": {"path": "labels.tif", "axes": "ZYX", "shape_zyx": list(labels.shape),
                               "exhaustive": True, "task": "prompted",
                               "labels": {"foreground": [7, 23], "background": [0]},
                               "object_labels": {7: [7], 23: [23]}}}
    path = root / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    write_json(root / "prompts.json", {"schema_version": 2, "coordinates": "input_tiff_pixels_xy",
        "objects": [{"object_id": 7, "z": 2, "origin": "synthetic", "points": [[6, 5]], "labels": [1]},
                    {"object_id": 23, "z": 4, "origin": "synthetic", "points": [[12, 10]], "labels": [1]}]})
    cfg = {"manifest": str(path), "output_dir": str(root / "run"), "seed": 0,
           "backend": {"name": "toy", "max_distance": 3.},
           "preprocessing": {"mode": "fixed", "lower": 0, "upper": 255},
           "prediction": {"max_frames": 9, "export_tiff": True},
           "protocol": {"enabled": True, "persistent_instances": True}}
    return root, cfg, manifest, labels
