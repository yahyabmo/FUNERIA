"""Inventaire descriptif : ne déduit ni l'urne physique ni la signification des labels."""
from __future__ import annotations
import argparse
from pathlib import Path
import tifffile
from .io.json_utils import write_json


def inventory(directory: Path) -> dict:
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    records = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in (".tif", ".tiff") or not path.is_file():
            continue
        record = {"path": str(path.resolve()), "size_bytes": path.stat().st_size}
        try:
            with tifffile.TiffFile(path) as tif:
                record["series"] = [{"index": i, "shape_on_disk": s.shape, "declared_axes": s.axes,
                                     "dtype": str(s.dtype), "pages": len(s.pages),
                                     "first_page_compression": str(s.pages[0].compression)}
                                    for i, s in enumerate(tif.series)]
                record["ome_metadata"] = tif.ome_metadata
                record["imagej_metadata"] = tif.imagej_metadata
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
    return {"schema_version": 1, "kind": "inventory_not_validated_manifest", "files": records,
            "note": "Axes TIFF déclarés non confirmés ; aucune inférence sémantique/physique."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("inventory.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Le fichier de sortie existe déjà.")
    result = inventory(args.directory)
    write_json(args.output, result)
    print(f"{len(result['files'])} TIFF inventoriés dans {args.output}")


if __name__ == "__main__":
    main()
