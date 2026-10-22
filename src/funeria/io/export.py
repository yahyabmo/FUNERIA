"""Exports TIFF sans interpolation. Le sidecar donne le placement dans le TIFF source."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import tifffile
from .json_utils import read_document, write_json


def export_tiffs(predictions: str | Path) -> None:
    folder = Path(predictions)
    metadata = read_document(folder / "metadata.json")
    if not metadata.get("complete"):
        raise ValueError("Prédictions incomplètes.")
    for name in ("union", "instances"):
        arr = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        try:
            tifffile.imwrite(folder / f"{name}.tif", data=(arr[z] for z in range(len(arr))),
                             shape=arr.shape, dtype=arr.dtype, bigtiff=True,
                             photometric="minisblack", metadata={"axes": "ZYX"})
        finally:
            arr._mmap.close()
    write_json(folder / "geometry.json", metadata)


def restore_to_source_grid(predictions: str | Path, output: str | Path) -> None:
    """Replace les labels du crop ; couverture distincte : hors crop != fond prédit."""
    folder, output = Path(predictions), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    meta = read_document(folder / "metadata.json")
    if not meta.get("complete"):
        raise ValueError("Prédictions incomplètes.")
    src = np.load(folder / "instances.npy", mmap_mode="r", allow_pickle=False)
    shape = tuple(meta["source_shape_zyx"])
    (z0, z1), (y0, y1), (x0, x1) = [meta["crop_bounds"][a] for a in "zyx"]
    def planes(coverage=False):
        for z in range(shape[0]):
            arr = np.zeros(shape[1:], dtype=np.uint8 if coverage else np.uint32)
            if z0 <= z < z1:
                arr[y0:y1, x0:x1] = 1 if coverage else src[z-z0]
            yield arr
    try:
        for name, cov in (("instances", False), ("coverage", True)):
            tifffile.imwrite(output / f"{name}.tif", data=planes(cov), shape=shape,
                             dtype=np.uint8 if cov else np.uint32, bigtiff=True,
                             photometric="minisblack", metadata={"axes": "ZYX"})
        write_json(output / "geometry.json", meta)
    finally:
        src._mmap.close()
