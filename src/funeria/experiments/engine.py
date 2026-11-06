"""Réutiliser la configuration et le point d'entrée d'inférence existants."""
from __future__ import annotations
from pathlib import Path
from ..geometry import Crop
from ..io.manifest import load_episode
from ..io.json_utils import read_document
from .config import absolute, merge
from .regions import resolve_region
from .source import rebase_spec


def engine_config(cfg: dict, cwd: Path, manifest: Path, output: Path, depth: int) -> dict:
    engine = read_document(absolute(cfg["engine_config"], cwd))
    if not isinstance(engine, dict):
        raise ValueError("engine_config doit désigner un mapping YAML du moteur d'inférence.")
    engine = merge(engine, cfg["engine_overrides"])
    allowed = {"manifest", "output_dir", "seed", "backend", "preprocessing", "prediction", "tracking", "protocol"}
    if set(engine) - allowed:
        raise ValueError(f"Clés non prises en charge par le runner : {set(engine)-allowed}")
    if not isinstance(engine.get("backend"), dict) or not isinstance(engine.get("preprocessing"), dict):
        raise ValueError("engine_config doit décrire backend et preprocessing.")
    checkpoint = engine["backend"].get("checkpoint")
    if checkpoint:
        engine["backend"]["checkpoint"] = str(absolute(checkpoint, cwd))
    if cfg["action"] == "run" and engine["backend"]["name"] != "toy":
        if not checkpoint or not Path(engine["backend"]["checkpoint"]).is_file():
            raise FileNotFoundError("Checkpoint absent : corriger backend.checkpoint dans engine_config.")
    engine["manifest"], engine["output_dir"] = str(manifest), str(output)
    if cfg["protocol"]["enabled"]:
        engine["protocol"] = cfg["protocol"].copy()
        if engine["protocol"]["responses"]:
            engine["protocol"]["responses"] = str(absolute(engine["protocol"]["responses"], cwd))
        engine["seed"] = cfg["protocol"]["seed"]
    engine.setdefault("prediction", {})["max_frames"] = depth
    # model_config reste un chemin de package SAM, pas un chemin absolu local.
    return engine


def output_estimate(shape: tuple, count: int | None, engine: dict) -> dict:
    voxels = int(shape[0]) * int(shape[1]) * int(shape[2])
    pred = engine.get("prediction", {})
    size = None
    if count is not None:
        # object_masks(uint8), union(uint8), instances(uint32), exports union/instances.
        per_voxel = count + 5 + (5 if pred.get("export_tiff", True) else 0)
        per_voxel += 4 * count if pred.get("save_logits", False) else 0
        size = voxels * per_voxel
        if engine.get("protocol", {}).get("enabled"):
            size += voxels * count * 4  # Scores sur disque, réutilisés entre pilote et replay.
    return {"voxels": voxels, "dense_output_bytes": size,
            "dense_output_gb": size / 1e9 if size is not None else None,
            "note": "Données denses NPY/TIFF hors en-têtes, logs, RAM, VRAM, caches et états du modèle."}


def enforce_budget(estimate: dict, limits: dict) -> None:
    size, maximum = estimate["dense_output_gb"], limits["max_output_gb"]
    if size is not None and maximum is not None and size > maximum:
        raise ValueError(f"Sorties estimées {size:.2f} Go > limits.max_output_gb={maximum}. "
                         "Réduire la région/les objets ou relever explicitement cette limite.")


def native_config(cfg: dict, cwd: Path, directory: Path):
    engine = read_document(absolute(cfg["engine_config"], cwd))
    if not isinstance(engine, dict):
        raise ValueError("engine_config doit designer un mapping YAML.")
    engine = merge(engine, cfg["engine_overrides"])
    source = cfg["source"]["manifest"] or engine.get("manifest")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Fournir source.manifest ou manifest dans engine_config.")
    episode = load_episode(absolute(source, cwd))
    engine["manifest"] = str(episode.manifest_path)
    engine["output_dir"] = str((directory / "run").resolve())
    if engine.get("backend", {}).get("checkpoint"):
        engine["backend"]["checkpoint"] = str(absolute(engine["backend"]["checkpoint"], cwd))
    responses = engine.get("protocol", {}).get("responses")
    if responses:
        engine["protocol"]["responses"] = str(absolute(responses, cwd))
    workflow, options = cfg["workflow"], cfg["region"]
    original = Crop.from_dict(engine["crop"]) if engine.get("crop") else episode.crop
    if workflow == "automatic" and engine.get("z_bounds") is not None:
        original = Crop(tuple(engine["z_bounds"]), original.y, original.x)
    if options["mode"] == "inherit":
        region = Crop(tuple(options["z_bounds"]) if options["z_bounds"] is not None else original.z,
                      tuple(options["y"]) if options["y"] is not None else original.y,
                      tuple(options["x"]) if options["x"] is not None else original.x)
        region.validate_in(episode.image.shape_zyx)
        anchor = options["anchor_z"] if options["anchor_z"] is not None else episode.anchor_z
    else:
        region, anchor = resolve_region(options, episode.image.shape_zyx, episode.anchor_z)
    maximum = cfg["limits"]["max_frames"]
    if maximum is not None and region.shape[0] > maximum:
        raise ValueError(f"{region.shape[0]} coupes > limits.max_frames={maximum}.")
    document = None
    if workflow in ("rapid", "cubes"):
        engine["crop"] = {axis: list(getattr(region, axis)) for axis in "zyx"}
    elif workflow in ("prediction", "automatic"):
        manifest_crop = region if workflow == "prediction" else Crop(episode.crop.z, region.y, region.x)
        if workflow == "automatic":
            anchor = episode.anchor_z
            if region.z != original.z or engine.get("z_bounds") is not None:
                engine["z_bounds"] = list(region.z)
        manifest_crop.local_z(anchor)
        if manifest_crop != episode.crop or anchor != episode.anchor_z:
            document = read_document(episode.manifest_path)
            document["image"] = rebase_spec(document["image"], episode.manifest_path.parent)
            if document.get("annotation"):
                document["annotation"] = rebase_spec(document["annotation"], episode.manifest_path.parent)
            document.update(crop=manifest_crop.metadata()["crop_bounds"], anchor_z=anchor,
                            prompts=str(episode.prompts_path))
            engine["manifest"] = str((directory / "inputs/manifest.yaml").resolve())
    return engine, episode, region, document
