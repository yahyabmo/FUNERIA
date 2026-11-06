"""CLI expérimentale : cubes chevauchants, propagation multi-axe et mémoire géométrique."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from .contracts import Episode
from .cubes.explorer import CubeExplorer
from .cubes.geometry import CubeOptions, iter_cubes
from .cubes.memory import ObjectMemory
from .cubes.sam2 import CubeSam2
from .geometry import Crop
from .io.export import export_tiffs
from .io.json_utils import read_document, write_json
from .io.manifest import load_episode
from .io.tiff import TiffVolume
from .preprocessing import fit_window
from .tracking.resources import discovery_run


def plan(config: dict) -> tuple[Episode, Crop, CubeOptions, list[Crop]]:
    allowed = {"manifest", "output_dir", "seed", "crop", "preprocessing", "backend",
               "discovery", "cubes", "export_tiff"}
    if set(config) - allowed:
        raise ValueError(f"Clés de configuration inconnues : {set(config) - allowed}")
    seed = config.get("seed", 0)
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("seed doit être entier dans [0, 2**32[.")
    if type(config.get("export_tiff", True)) is not bool:
        raise ValueError("export_tiff doit être booléen.")
    if config["backend"].get("name") != "sam2":
        raise ValueError("Le mode cubes requiert backend.name=sam2.")
    options = CubeOptions(**config.get("cubes", {}))
    episode = load_episode(config["manifest"])
    region = Crop.from_dict(config["crop"]) if config.get("crop") is not None else episode.crop
    region.validate_in(episode.image.shape_zyx)
    if any(getattr(region, a)[0] < getattr(episode.crop, a)[0]
           or getattr(region, a)[1] > getattr(episode.crop, a)[1] for a in "zyx"):
        raise ValueError("Le crop exploré doit rester dans celui du manifeste.")
    cubes = list(islice(iter_cubes(region, options), options.max_cubes + 1))
    if len(cubes) > options.max_cubes:
        raise ValueError("Nombre de cubes supérieur à max_cubes : commencer par une région "
                         "plus petite ou augmenter explicitement cette limite.")
    return episode, region, options, cubes


def run(config: dict) -> Path:
    episode, region, options, cubes = plan(config)
    resolved = {**config, "crop": region.metadata()["crop_bounds"], "cubes": asdict(options)}
    with discovery_run(resolved, episode, "experimental_unvalidated_cube_identities") as (out, summary, cleanup):
        write_json(out / "cube_plan.json", {"axes": options.axes, "cubes": [cube.metadata() for cube in cubes]})
        with TiffVolume(episode.image) as reader:
            window, window_meta = fit_window(reader, region, config["preprocessing"])
            write_json(out / "preprocessing.json", window_meta)
            backend = CubeSam2(config["backend"], config["discovery"])
            cleanup.callback(backend.close)
            description = backend.describe()
            write_json(out / "backend.json", description)
            with ObjectMemory(out / "predictions", region, options) as memory:
                explorer = CubeExplorer(memory, backend, window, options,
                                        config["discovery"].get("foreground_threshold", 60.0))
                for index, cube in enumerate(cubes):
                    explorer.process(reader, cube, index)
                    print(f"[{index + 1}/{len(cubes)}] cube={cube.z},{cube.y},{cube.x} "
                          f"objets={len(memory.objects)} candidats={explorer.attempts}", flush=True)
                description = backend.describe()
                write_json(out / "backend.json", description)
                memory.finish({"volume_id": episode.volume_id,
                               "source_shape_zyx": episode.image.shape_zyx,
                               "source_axes": episode.image.axes,
                               "spacing_zyx": episode.spacing_zyx, "unit": episode.unit,
                               "backend": description})
                summary.update(objects=len(memory.objects), decisions=memory.decisions)
            if config.get("export_tiff", True):
                export_tiffs(out / "predictions")
        rejected = sum(count for decision, count in summary["decisions"].items()
                       if decision not in ("new", "matched"))
        if rejected:
            print(f"Attention : {rejected} observations écartées ; consulter "
                  f"{out / 'predictions/observations.jsonl'}.", flush=True)
        if not summary["objects"]:
            print("Aucun objet découvert : vérifier la région, la grille et les filtres. "
                  "Ce résultat ne prouve pas l'absence d'ossements.", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--crop", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    parser.add_argument("--check-only", action="store_true",
                        help="Vérifier le TIFF et le pavage sans charger SAM2 ni créer un run.")
    args = parser.parse_args()
    config = read_document(args.config)
    for key in ("manifest", "output"):
        if getattr(args, key) is not None:
            config["output_dir" if key == "output" else key] = getattr(args, key)
    if args.device:
        config["backend"] = {**config["backend"], "device": args.device}
    if args.crop:
        config["crop"] = {axis: args.crop[2 * i:2 * i + 2] for i, axis in enumerate("zyx")}
    if args.check_only:
        episode, region, options, cubes = plan(config)
        with TiffVolume(episode.image):
            pass
        print(f"Région ZYX : {region.z}, {region.y}, {region.x} ; {len(cubes)} cubes ; axes {options.axes}.")
        print("Aucun modèle chargé. Aucun résultat créé. Limites : "
              f"{options.max_candidates_per_cube} candidats/cube, côtés <=128 voxels.")
    else:
        print(f"Résultats expérimentaux : {run(config)}")


if __name__ == "__main__":
    main()
