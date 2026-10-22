"""Fabrique des données SYNTHÉTIQUES pour tester le logiciel, pas pour mesurer SAM."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import tifffile
import yaml
from .io.json_utils import write_json


def create_demo(destination: str | Path) -> Path:
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    shape = (17, 64, 96)
    z, y, x = np.indices(shape)
    first = ((z-8)/6)**2 + ((y-27)/9)**2 + ((x-(28+0.35*(z-8)))/9)**2 <= 1
    second = ((z-8)/5)**2 + ((y-38)/7)**2 + ((x-(68-0.25*(z-8)))/7)**2 <= 1
    labels = first.astype(np.uint16) + 2*second.astype(np.uint16)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 60, size=shape, dtype=np.uint16)
    image[first], image[second] = 800, 920
    for name, array in (("volume", image), ("labels", labels)):
        tifffile.imwrite(dest / f"{name}.tif", array, photometric="minisblack", metadata={"axes": "ZYX"})
    manifest = {"schema_version": 1, "episode_id": "synthetic_two_objects", "specimen_id": "SYNTHETIC",
                "volume_id": "synthetic_volume", "split": "development", "spacing_zyx": None, "unit": None,
                "image": {"path": "volume.tif", "axes": "ZYX", "shape_zyx": list(shape)},
                "crop": {"z": [2, 15], "y": [4, 60], "x": [6, 90]}, "anchor_z": 8,
                "prompts": "prompts.json",
                "annotation": {"path": "labels.tif", "axes": "ZYX", "shape_zyx": list(shape),
                               "exhaustive": True, "task": "prompted",
                               "labels": {"foreground": [1, 2], "background": [0], "ignore": []},
                               "object_labels": {7: [1], 9: [2]}}}
    (dest / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    write_json(dest / "prompts.json", {"schema_version": 1, "coordinates": "input_tiff_pixels_xy", "objects": [
        {"object_id": 7, "z": 8, "origin": "synthetic", "points": [[28, 27]], "labels": [1]},
        {"object_id": 9, "z": 8, "origin": "synthetic", "points": [[68, 38]], "labels": [1]}]})
    return dest / "manifest.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="examples/demo")
    args = parser.parse_args()
    print(f"Manifeste synthétique : {create_demo(args.output)}")


if __name__ == "__main__":
    main()
