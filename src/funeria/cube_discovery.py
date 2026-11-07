"""CLI expérimentale : cubes chevauchants, propagation multi-axe et mémoire géométrique."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from time import perf_counter
import numpy as np
from .contracts import Episode
from .cubes.explorer import CubeExplorer
from .cubes.geometry import CubeOptions, iter_cubes
from .cubes.initial import initial_spec, load_initial_masks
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
               "discovery", "cubes", "export_tiff", "initial_masks"}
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
    support = initial_spec(config, episode, region)
    if support is not None:
        _, z, _ = support
        if options.initialization != "all_anchors" or "z" not in options.axes or z >= cubes[0].z[1]:
            raise ValueError("GT : all_anchors, axe z et ancrage dans le premier etage de cubes requis.")
        if options.discovery_period is not None and options.discovery_origin_z != z:
            raise ValueError("discovery_origin_z doit correspondre a initial_masks.z.")
    return episode, region, options, cubes


def run(config: dict) -> Path:
    episode, region, options, cubes = plan(config)
    resolved = {**config, "crop": region.metadata()["crop_bounds"], "cubes": asdict(options)}
    with discovery_run(resolved, episode, "experimental_unvalidated_cube_identities") as (out, summary, cleanup):
        write_json(out / "cube_plan.json", {"axes": options.axes, "cubes": [cube.metadata() for cube in cubes]})
        with TiffVolume(episode.image) as reader:
            initial_z, masks = load_initial_masks(config, episode, region)
            if masks:
                np.save(out / "initial_masks.npy", np.stack(list(masks.values())), allow_pickle=False)
                write_json(out / "gt_support.json", {
                    "origin": "simulated_from_gt", "oracle": True, "z": initial_z,
                    "labels": list(masks), "crop": region.metadata()["crop_bounds"],
                    "pixels": {label: int(mask.sum()) for label, mask in masks.items()},
                    "note": "GT sur un seul plan ; identites geometriques non validees."})
            window, window_meta = fit_window(reader, region, config["preprocessing"])
            write_json(out / "preprocessing.json", window_meta)
            backend = CubeSam2(config["backend"], config["discovery"])
            cleanup.callback(backend.close)
            description = backend.describe()
            write_json(out / "backend.json", description)
            with ObjectMemory(out / "predictions", region, options) as memory:
                explorer = CubeExplorer(memory, backend, window, options,
                                        config["discovery"].get("foreground_threshold", 60.0),
                                        initial_masks=masks, initial_z=initial_z,
                                        grid_stride=config["discovery"].get("grid_stride", 32))
                timings = []
                for index, cube in enumerate(cubes):
                    start = perf_counter()
                    before = explorer.stats.copy()
                    explorer.process(reader, cube, index)
                    elapsed = perf_counter() - start
                    timings.append({"cube": index, "seconds": elapsed,
                                    **{key: value - before[key] for key, value in explorer.stats.items()}})
                    print(f"[{index + 1}/{len(cubes)}] cube={cube.z},{cube.y},{cube.x} "
                          f"objets={len(memory.objects)} candidats={explorer.attempts} "
                          f"temps={elapsed:.2f}s", flush=True)
                write_json(out / "cube_prompts.json", {"events": explorer.prompt_events,
                           "note": "discovery_point = vrai prompt ; mask_anchor = repere du masque, pas un point SAM."})
                seconds = sum(row["seconds"] for row in timings)
                write_json(out / "performance.json", {
                    "cubes": timings, "totals": explorer.stats, "processing_seconds": seconds,
                    "propagated_frames_per_second": explorer.stats["propagated_frames"] / seconds if seconds else 0})
                description = backend.describe()
                write_json(out / "backend.json", description)
                memory.finish({"volume_id": episode.volume_id,
                               "source_shape_zyx": episode.image.shape_zyx,
                               "source_axes": episode.image.axes,
                               "spacing_zyx": episode.spacing_zyx, "unit": episode.unit,
                               "backend": description, "oracle_initialization": bool(masks)})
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
    parser.add_argument("--precision", choices=("float32", "bfloat16"),
                        help="bfloat16 ~x3 plus rapide mais change des voxels : etude seulement.")
    parser.add_argument("--memory-attention-kernel", choices=("default", "math"),
                        help="math : attention memoire fp32 par blocs, sorties identiques mesurees, ~x1.24.")
    parser.add_argument("--crop", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    parser.add_argument("--check-only", action="store_true",
                        help="Vérifier le TIFF et le pavage sans charger SAM2 ni créer un run.")
    parser.add_argument("--gt-mask", help="TIFF de support GT ; uniquement le plan --anchor-z sera lu.")
    parser.add_argument("--gt-labels", type=int, nargs="+")
    parser.add_argument("--anchor-z", type=int)
    parser.add_argument("--discovery-period", type=int, help="Decouverte Z tous les D plans globaux, vote inchange.")
    for flag, target, value_type in (
        ("foreground-threshold", "foreground_threshold", float), ("pred-iou-thresh", "pred_iou_thresh", float),
        ("grid-stride", "grid_stride", int), ("points-per-batch", "points_per_batch", int),
        ("min-area", "min_area", int), ("max-area-ratio", "max_area_ratio", float),
    ):
        parser.add_argument(f"--{flag}", dest=target, type=value_type)
    parser.add_argument("--report", action="store_true", help="Generer le rapport HTML et le visualiseur local.")
    args = parser.parse_args()
    config = read_document(args.config)
    for key in ("manifest", "output"):
        if getattr(args, key) is not None:
            config["output_dir" if key == "output" else key] = getattr(args, key)
    if args.device:
        config["backend"] = {**config["backend"], "device": args.device}
    for key in ("precision", "memory_attention_kernel"):
        if getattr(args, key) is not None:
            config["backend"] = {**config["backend"], key: getattr(args, key)}
    if args.crop:
        config["crop"] = {axis: args.crop[2 * i:2 * i + 2] for i, axis in enumerate("zyx")}
    if args.gt_mask:
        episode = load_episode(config["manifest"])
        if args.gt_labels is None:
            parser.error("--gt-mask exige --gt-labels (ne pas deviner les labels d'os).")
        config["initial_masks"] = {"path": args.gt_mask, "axes": "ZYX",
                                  "shape_zyx": list(episode.image.shape_zyx),
                                  "z": args.anchor_z if args.anchor_z is not None else episode.anchor_z,
                                  "labels": args.gt_labels}
    elif args.gt_labels is not None:
        if not config.get("initial_masks"):
            parser.error("--gt-labels exige --gt-mask ou initial_masks dans le YAML.")
        config["initial_masks"]["labels"] = args.gt_labels
    if args.anchor_z is not None:
        if config.get("initial_masks"):
            config["initial_masks"]["z"] = args.anchor_z
        config.setdefault("cubes", {})["discovery_origin_z"] = args.anchor_z
    if args.discovery_period is not None:
        config.setdefault("cubes", {})["discovery_period"] = args.discovery_period
    if config.get("initial_masks") and config.get("cubes", {}).get("discovery_period") is not None:
        config["cubes"]["discovery_origin_z"] = config["initial_masks"]["z"]
    for key in ("foreground_threshold", "pred_iou_thresh", "grid_stride", "points_per_batch",
                "min_area", "max_area_ratio"):
        value = getattr(args, key)
        if value is not None:
            config["discovery"] = {**config["discovery"], key: value}
    if args.check_only:
        episode, region, options, cubes = plan(config)
        with TiffVolume(episode.image):
            pass
        z, masks = load_initial_masks(config, episode, region)
        print(f"Région ZYX : {region.z}, {region.y}, {region.x} ; {len(cubes)} cubes ; axes {options.axes}.")
        print("Aucun modèle chargé. Aucun résultat créé. Limites : "
              f"{options.max_candidates_per_cube} candidats/cube, côtés <=128 voxels.")
        if masks:
            print(f"Support GT (oracle) : Z={z}, labels={list(masks)}, pixels={[int(m.sum()) for m in masks.values()]}.")
    else:
        out = run(config)
        print(f"Résultats expérimentaux : {out}")
        if args.report:
            from .reports.build import build_report
            report = build_report(out, out / "report")
            print(f"Rapport : {report}\nOuvrir : {(report.parent / 'viewer.html').as_uri()}")


if __name__ == "__main__":
    main()
