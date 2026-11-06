"""Demonstration explicite : decouverte espacee, suivi Z et budget d'objets borne."""
from dataclasses import asdict
import argparse
from .cubes.sam2 import CubeSam2
from .discovery_stream import DiscoverySchedule, explore
from .geometry import Crop
from .io.export import export_tiffs
from .io.instance_stream import InstanceStreamStore
from .io.json_utils import read_document, write_json
from .io.manifest import load_episode
from .io.tiff import TiffVolume
from .preprocessing import fit_window
from .tracking.resources import discovery_run


def plan(config):
    allowed = {"manifest", "output_dir", "seed", "crop", "preprocessing", "backend",
               "discovery", "schedule", "export_tiff"}
    if set(config) - allowed:
        raise ValueError(f"Cles inconnues : {set(config) - allowed}")
    seed = config.get("seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Graine entiere dans [0,2**32[ requise.")
    if config["backend"].get("name") != "sam2":
        raise ValueError("backend.name=sam2 requis.")
    if type(config.get("export_tiff", True)) is not bool:
        raise ValueError("export_tiff booleen requis.")
    episode = load_episode(config["manifest"])
    crop = Crop.from_dict(config["crop"])
    crop.validate_in(episode.image.shape_zyx)
    if any(getattr(crop, a)[0] < getattr(episode.crop, a)[0]
           or getattr(crop, a)[1] > getattr(episode.crop, a)[1] for a in "zyx"):
        raise ValueError("Crop hors du manifeste.")
    schedule = DiscoverySchedule(**config["schedule"])
    schedule.validate_region(crop)
    return episode, crop, schedule


def run(config):
    episode, crop, schedule = plan(config)
    resolved = {**config, "schedule": asdict(schedule)}
    with discovery_run(resolved, episode, "budgeted_automatic_discovery_no_validated_reference") as (out, summary, cleanup):
        backend = CubeSam2(config["backend"], config["discovery"])
        cleanup.callback(backend.close)
        write_json(out / "backend.json", {**backend.describe(), "mode": "automatic_z_tracking",
                                         "cross_cube_memory": None})
        with TiffVolume(episode.image) as reader:
            window, window_meta = fit_window(reader, crop, config["preprocessing"])
            write_json(out / "preprocessing.json", window_meta)
            with InstanceStreamStore(out / "predictions", crop.shape) as store:
                objects = explore(reader, crop, window, backend, store, schedule,
                                  config["discovery"].get("foreground_threshold", 60.), out)
                write_json(out / "objects.json", {"objects": objects})
                store.finish({**crop.metadata(), "episode_id": episode.episode_id,
                              "volume_id": episode.volume_id,
                              "source_shape_zyx": episode.image.shape_zyx,
                              "source_axes": episode.image.axes,
                              "spacing_zyx": episode.spacing_zyx, "unit": episode.unit,
                              "birth_z": {str(obj["object_id"]): obj["birth_z"] for obj in objects},
                              "discovery_schedule": asdict(schedule),
                              "direction": "forward_only", "axes_used": ["z"],
                              "exhaustive_discovery": False,
                              "selection_policy": "score_desc_then_generator_order",
                              "background_filter": config["discovery"].get("foreground_threshold", 60.)})
        if config.get("export_tiff", True):
            export_tiffs(out / "predictions")
        summary["objects"] = len(objects)
        if not objects:
            print("Aucun objet initialise : ce resultat ne prouve pas l'absence d'os.", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = read_document(args.config)
    if args.output:
        config["output_dir"] = args.output
    if args.check_only:
        episode, crop, schedule = plan(config)
        with TiffVolume(episode.image):
            pass
        print(f"Region {crop.metadata()['crop_bounds']}, {crop.shape[0]} coupes, "
              f"ancrages {schedule.anchors}, maximum {schedule.max_objects} objets.")
    else:
        print(f"Resultats : {run(config)}")


if __name__ == "__main__":
    main()
