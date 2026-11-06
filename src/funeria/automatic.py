"""CLI SAM2 automatique : grille par coupe, sans prompts GT ni suivi vidéo."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import time
from .backends.sam2_automatic import Sam2AutomaticBackend
from .geometry import Crop
from .io.automatic import UnionStore
from .io.json_utils import read_document, write_json
from .io.manifest import load_episode
from .io.tiff import TiffVolume
from .preprocessing import fit_window
from .tracking.resources import discovery_run


def plan(config: dict):
    allowed = {"manifest", "output_dir", "seed", "preprocessing", "backend", "max_frames", "z_bounds"}
    if set(config) - allowed:
        raise ValueError(f"Clés de configuration inconnues : {set(config) - allowed}")
    cfg = dict(config)
    args = dict(cfg["backend"])
    if args.pop("name") != "sam2_automatic":
        raise ValueError("Cette CLI attend backend.name=sam2_automatic, pas un moteur vidéo.")
    seed, maximum = cfg.get("seed", 0), cfg.get("max_frames", 128)
    if type(seed) is not int or not 0 <= seed < 2**32 or type(maximum) is not int or maximum < 1:
        raise ValueError("seed entier dans [0, 2**32[ et max_frames entier positif requis.")
    episode = load_episode(cfg["manifest"])
    crop = episode.crop
    if cfg.get("z_bounds") is not None:
        crop = Crop(tuple(cfg["z_bounds"]), crop.y, crop.x)
        if crop.z[0] < episode.crop.z[0] or crop.z[1] > episode.crop.z[1]:
            raise ValueError("z_bounds doit rester dans le crop du manifeste.")
    crop.validate_in(episode.image.shape_zyx)
    if crop.shape[0] > maximum:
        raise ValueError("Épisode trop long pour max_frames.")
    return episode, crop


def run(config: dict) -> Path:
    episode, crop = plan(config)
    cfg = dict(config)
    args = dict(cfg["backend"])
    args.pop("name")
    with discovery_run(cfg, episode, "automatic_discovery_no_validated_reference", experimental=False) as (out, _, cleanup):
        backend = Sam2AutomaticBackend(**args)
        cleanup.callback(backend.close)
        write_json(out / "backend.json", backend.describe())
        with TiffVolume(episode.image) as reader:
            window, window_meta = fit_window(reader, episode.crop, cfg["preprocessing"])
            write_json(out / "preprocessing.json", window_meta)
            with UnionStore(out / "predictions", crop.shape) as store, (
                    out / "discovery_slices.csv").open("w", newline="", encoding="utf-8") as handle:
                fields = ["z", "points", "proposals", "kept_masks", "foreground_pixels", "roi_pixels", "seconds"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index, z in enumerate(range(*crop.z)):
                    start = time.perf_counter()
                    raw = reader.plane(z, crop)
                    union, stats = backend.segment(window.rgb(raw), raw)
                    store.write(index, union)
                    writer.writerow({"z": z, **stats, "seconds": time.perf_counter() - start})
                    handle.flush()
                    print(f"[{index+1}/{crop.shape[0]}] Z={z} points={stats['points']} "
                          f"masques={stats['kept_masks']} pixels={stats['foreground_pixels']}", flush=True)
                store.finish({**crop.metadata(), "volume_id": episode.volume_id,
                              "source_shape_zyx": episode.image.shape_zyx,
                              "source_axes": episode.image.axes, "backend": backend.describe(),
                              "spacing_zyx": episode.spacing_zyx, "unit": episode.unit})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--z", type=int, nargs=2, metavar=("START", "STOP"),
                        help="Bornes Z globales [début, fin[ pour un contrôle court.")
    args = parser.parse_args()
    cfg = read_document(args.config)
    if args.manifest:
        cfg["manifest"] = args.manifest
    if args.output:
        cfg["output_dir"] = args.output
    if args.device:
        cfg["backend"] = {**cfg["backend"], "device": args.device}
    if args.z is not None:
        cfg["z_bounds"] = args.z
    print(f"Résultats : {run(cfg)}")


if __name__ == "__main__":
    main()
