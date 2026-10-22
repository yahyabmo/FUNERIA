from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import tifffile
import yaml
from funeria.experiments.config import normalize


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    shape = (100, 48, 64)
    raw = np.zeros(shape, dtype=np.uint16)
    yy, xx = np.indices(shape[1:])
    points = []
    for label, (y, x) in enumerate(((y, x) for y in (8, 24, 40) for x in (8, 24, 40, 56)), 1):
        region = (yy-y)**2 + (xx-x)**2 <= 9
        raw[15:86, region] = label
        points.append((x, y))
    image = np.where(raw > 0, 900, 20).astype(np.uint16)
    for filename, arr in (("image.tif", image), ("mask.tif", raw)):
        tifffile.imwrite(root / filename, arr, photometric="minisblack", metadata={"axes": "ZYX"})
    manifest = {"schema_version": 1, "episode_id": "synthetic", "specimen_id": "TEST",
                "volume_id": "TEST_VOLUME", "split": "development", "spacing_zyx": None, "unit": None,
                "image": {"path": "image.tif", "axes": "ZYX", "shape_zyx": list(shape), "series": 0},
                "crop": {"z": [40, 60], "y": [0, 48], "x": [0, 64]}, "anchor_z": 50,
                "prompts": "prompts.json", "annotation": {
                    "path": "mask.tif", "axes": "ZYX", "shape_zyx": list(shape), "series": 0,
                    "exhaustive": True, "task": "prompted", "labels": {
                        "foreground": list(range(1, 13)), "background": [0], "ignore": []},
                    "object_labels": {101: [1], 102: [2]}}}
    (root / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (root / "prompts.json").write_text(json.dumps({"schema_version": 1, "coordinates": "input_tiff_pixels_xy",
        "objects": [{"object_id": 101+i, "z": 50, "origin": "manual", "points": [list(points[i])],
                     "labels": [1]} for i in range(2)]}), encoding="utf-8")
    engine = {"seed": 0, "backend": {"name": "toy"}, "preprocessing": {"mode": "fixed", "lower": 0, "upper": 1000},
              "prediction": {"max_frames": 4, "export_tiff": True, "save_logits": False},
              "tracking": {"enabled": False}}
    (root / "engine.yaml").write_text(yaml.safe_dump(engine), encoding="utf-8")
    cfg = normalize({"source": {"manifest": "manifest.yaml"}, "region": {"center_z": 50, "depth": 12},
                     "objects": {"count": 4, "min_area": 1}, "engine_config": "engine.yaml",
                     "output": {"root": "runs"}, "action": "prepare"})
    return root, cfg, manifest, raw
