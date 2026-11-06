"""Prepare an explicitly oracle, mask-initialized tracking control; no inference."""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
import yaml
from .geometry import Crop
from .io.json_utils import read_document, write_json
from .io.manifest import load_episode, volume_spec
from .io.tiff import TiffVolume
from .prompts import load_prompts


def prepare(source: Path, engine: Path | dict, output: Path, z_bounds=(52, 320),
            supports=(52, 80), min_area=50, max_objects=16, *, region: Crop | None = None):
    if (type(min_area) is not int or min_area < 1 or type(max_objects) is not int or max_objects < 1
            or not supports or list(supports) != sorted(set(supports))
            or any(type(z) is not int for z in supports)):
        raise ValueError("Supports Z tries, aire et plafond entiers positifs requis.")
    episode = load_episode(source)
    if not episode.annotation:
        raise ValueError("Une annotation de reference explicite est requise pour ce controle guide.")
    crop = region or Crop(tuple(z_bounds), (0, episode.image.shape_zyx[1]), (0, episode.image.shape_zyx[2]))
    crop.validate_in(episode.image.shape_zyx)
    if supports[0] != crop.z[0] or any(not crop.z[0] <= z < crop.z[1] for z in supports):
        raise ValueError("Le premier support doit etre le debut du crop, tous les supports doivent etre dedans.")
    spec = volume_spec(episode.annotation, source.resolve().parent)
    if spec.shape_zyx != episode.image.shape_zyx:
        raise ValueError("Image et annotation doivent partager la grille source.")
    if episode.annotation.get("validity"):
        raise ValueError("Ce preparateur requiert une reference sans carte de validite partielle.")
    ignored = set(episode.annotation.get("labels", {}).get("ignore", []))
    chosen, labels = [], set()
    with TiffVolume(episode.image), TiffVolume(spec) as reader:
        if reader.dtype.kind not in "ui":
            raise ValueError("Reference a identifiants entiers requise.")
        for z in range(*crop.z):
            plane = reader.plane(z)
            local = plane[slice(*crop.y), slice(*crop.x)]
            values, counts = np.unique(local, return_counts=True)
            labels.update(int(value) for value in values if value > 0 and value not in ignored)
            if z in supports:
                existing = {oid for oid, _, _ in chosen}
                for value, count in zip(values, counts):
                    oid = int(value)
                    if oid > 0 and oid not in ignored and oid not in existing and count >= min_area:
                        mask = np.zeros(plane.shape, np.uint8)
                        mask[slice(*crop.y), slice(*crop.x)] = local == oid
                        chosen.append((oid, z, mask))
    if not chosen or len(chosen) > max_objects:
        raise ValueError(f"{len(chosen)} objets admissibles ; requis entre 1 et {max_objects}. Aucun tronquage implicite.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    events = []
    for oid, z, mask in chosen:
        path = output / f"support_id{oid}_z{z}.npy"
        np.save(path, mask, allow_pickle=False)
        events.append({"object_id": oid, "z": z, "action": "initialize",
                       "origin": "simulated_from_gt", "mask_path": str(path)})
    prompt_path = output / "prompts.json"
    write_json(prompt_path, {"schema_version": 2, "coordinates": "input_tiff_pixels_xy", "objects": events,
                            "generation": {"oracle": True, "source_mask": str(spec.path),
                                           "supports_z": list(supports), "min_area": min_area,
                                           "meaning": "Annotated masks supplied to SAM2, not automatic detections"}})
    manifest = deepcopy(read_document(source))
    manifest.update(episode_id=f"{episode.episode_id}_guided_masks", crop=crop.metadata()["crop_bounds"],
                    anchor_z=supports[0], prompts=str(prompt_path))
    manifest["image"]["path"] = str(episode.image.path)
    manifest["annotation"].update(path=str(spec.path), task="prompted",
                                  object_labels={oid: [oid] for oid, _, _ in chosen})
    manifest["annotation"]["labels"] = {"foreground": sorted(labels), "background": [0],
                                         "ignore": sorted(ignored)}
    manifest_path = output / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    config = deepcopy(engine if isinstance(engine, dict) else read_document(engine))
    config.update(manifest=str(manifest_path), output_dir=str(output.parent / (output.name + "_run")))
    config["prediction"]["max_frames"] = crop.shape[0]
    config["protocol"] = {"enabled": True, "initialization": "existing", "oracle": True,
                          "persistent_instances": True, "direction": "forward", "method": "memory",
                          "corrections": "none", "budget": 0, "seed": 0,
                          "holdout_z": [z for z in range(max(supports)+16, crop.z[1], 8)]}
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    verified = load_prompts(load_episode(manifest_path), scheduled=True)
    if len(verified) != len(chosen) or any(prompt.mask is None for prompt in verified):
        raise ValueError("Supports masques non verifies.")
    write_json(output / "preparation.json", {
        "status": "prepared", "oracle": True, "objects": len(chosen),
        "initial_ids": [oid for oid, z, _ in chosen if z == supports[0]],
        "later_ids": [oid for oid, z, _ in chosen if z != supports[0]],
        "crop": crop.metadata(), "supports_z": list(supports),
        "quality_scope": "Propagation from supplied annotated masks; not discovery quality"})
    return config_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("examples/manifest_SP141_US2187_inference.yaml"))
    parser.add_argument("--engine", type=Path, default=Path("configs/sam2.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z", type=int, nargs=2, default=[52, 320])
    parser.add_argument("--supports", type=int, nargs="+", default=[52, 80])
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--max-objects", type=int, default=16)
    args = parser.parse_args()
    print(prepare(args.source, args.engine, args.output, args.z, args.supports, args.min_area, args.max_objects))


if __name__ == "__main__":
    main()
