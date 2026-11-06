"""Configuration -> manifeste et prompts enregistrés -> configuration du runner."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import yaml
from ..geometry import Crop
from ..cubes.geometry import initialization_count
from ..guided_demo import prepare as prepare_masks
from ..io.json_utils import read_document, write_json
from ..io.manifest import load_episode
from ..io.tiff import TiffVolume
from ..prompts import load_prompts
from .annotation import prepare_annotation
from .engine import engine_config, output_estimate, enforce_budget, native_config
from .source import build_context
from .supports import generate_supports
from .temporal_supports import generate_temporal_supports

MODULES = {"guided": "predict", "prediction": "predict", "guided_masks": "predict",
           "cubes": "cube_discovery", "rapid": "rapid_discovery", "automatic": "automatic"}


def prepare_case(cfg: dict, cwd: Path, directory: Path, cache: dict | None = None) -> dict:
    if cfg.get("workflow", "guided") != "guided":
        return prepare_native(cfg, cwd, directory)
    cache = {} if cache is None else cache
    directory.mkdir(parents=True, exist_ok=False)
    context = build_context(cfg, cwd)
    inputs = directory / "inputs"
    inputs.mkdir()
    manifest = inputs / "manifest.yaml"
    engine = engine_config(cfg, cwd, manifest, directory / "run", context.crop.shape[0])
    ids = cfg["objects"].get("ids")
    requested = len(ids) if cfg["objects"]["selection"] == "ids" and ids else cfg["objects"]["count"]
    if cfg["objects"]["mode"] == "existing":
        requested = None
    plan = {"action": cfg["action"], "source_manifest": str(context.episode.manifest_path),
            "shape_zyx": list(context.crop.shape), "crop": context.crop.metadata(),
            "anchor_z": context.anchor, "requested_objects": requested,
            "engine_name": engine["backend"]["name"], "selected_ids": None,
            "evaluation": cfg["evaluation"]["mode"],
            "estimate": output_estimate(context.crop.shape, requested, engine)}
    (directory / "experiment.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(directory / "plan.json", plan)
    print(f"  Région ZYX={context.crop.shape}, ancrage={context.anchor}, objets demandés={requested}", flush=True)
    if cfg["action"] == "plan":
        print("  Plan uniquement : pas de lecture des pixels ni de chargement du modèle.", flush=True)
        return plan
    with TiffVolume(context.episode.image):
        pass  # Vérifie l'image et sa grille sans charger le volume.
    temporal = cfg["protocol"]["enabled"]
    prompts, selection = (generate_temporal_supports(context, cfg) if temporal
                          else generate_supports(context, cfg["objects"]))
    selected = sorted({item["object_id"] for item in prompts["objects"]})
    plan["selected_ids"], plan["object_count"] = selected, len(selected)
    plan["estimate"] = output_estimate(context.crop.shape, len(selected), engine)
    write_json(directory / "selection.json", selection)
    write_json(directory / "plan.json", plan)
    enforce_budget(plan["estimate"], cfg["limits"])
    print(f"  Objets retenus : {selected}; sorties estimées {plan['estimate']['dense_output_gb']:.3f} Go", flush=True)
    annotation = prepare_annotation(context, cfg, prompts, cache)
    doc = deepcopy(context.document)
    doc.update({"episode_id": f"{context.episode.episode_id}_{directory.parent.name}_{directory.name}",
                "crop": {a: list(getattr(context.crop, a)) for a in "zyx"}, "anchor_z": context.anchor,
                "annotation": annotation, "prompts": "prompts.json"})
    write_json(inputs / "prompts.json", prompts)
    manifest.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    # Contrat réel du runner : vérifie les points/boîtes, ancrages et masques de support.
    load_prompts(load_episode(manifest), scheduled=temporal)
    (inputs / "predict.yaml").write_text(yaml.safe_dump(engine, sort_keys=False), encoding="utf-8")
    signature = {"coordinates": prompts["coordinates"], "objects": prompts["objects"]}
    plan["prompt_signature_sha256"] = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    plan["evaluation_enabled"] = annotation is not None
    write_json(directory / "plan.json", plan)
    return plan


def validate_engine(workflow: str, engine: dict, episode, region: Crop) -> dict:
    if workflow == "cubes":
        from ..cube_discovery import plan
        _, _, options, cubes = plan(engine)
        extra = initialization_count(region, options) if options.initialization == "first_z_layer" else 0
        return {"spatial_cubes": len(cubes) - extra, "cubes": asdict(options), "total_visits": len(cubes)}
    if workflow == "rapid":
        from ..rapid_discovery import plan
        _, _, schedule = plan(engine)
        return {"schedule": asdict(schedule)}
    if workflow == "automatic":
        from ..automatic import plan
        plan({**engine, "manifest": str(episode.manifest_path)})
        return {"tracked_instances": False}
    allowed = {"manifest", "output_dir", "seed", "backend", "preprocessing", "prediction", "tracking", "protocol"}
    if set(engine) - allowed:
        raise ValueError(f"Cles non prises en charge par predict : {set(engine) - allowed}")
    if workflow == "prediction":
        maximum = engine.get("prediction", {}).get("max_frames", 128)
        if type(maximum) is not int or maximum < region.shape[0]:
            raise ValueError("Region trop longue pour engine_overrides.prediction.max_frames.")
    return {}


def prepare_native(cfg: dict, cwd: Path, directory: Path) -> dict:
    engine, episode, region, document = native_config(cfg, cwd, directory)
    workflow = cfg["workflow"]
    details = validate_engine(workflow, engine, episode, region)
    requested = None
    estimate = {"dense_output_gb": None, "note": "Estimation disque non disponible pour ce moteur."}
    if workflow == "guided_masks":
        supports = cfg["mask_supports"]
        if supports["z"][0] != region.z[0] or any(not region.z[0] <= z < region.z[1] for z in supports["z"]):
            raise ValueError("mask_supports.z doit commencer au debut du crop et rester dedans.")
        if not episode.annotation:
            raise ValueError("guided_masks exige une annotation de reference explicite.")
        if "protocol" in cfg["engine_overrides"]:
            raise ValueError("guided_masks fixe le protocole oracle sans corrections ; utiliser guided pour E0-E5.")
        requested = supports["max_objects"]
        estimate = output_estimate(region.shape, requested, {**engine, "protocol": {"enabled": True}})
    elif workflow == "automatic":
        size = 2 * region.shape[0] * region.shape[1] * region.shape[2]
        estimate = {"dense_output_gb": size / 1e9, "dense_output_bytes": size,
                    "note": "Union NPY et TIFF, hors en-tetes, logs et caches."}
    elif workflow == "prediction":
        events = read_document(episode.prompts_path)["objects"]
        requested = len({e["object_id"] for e in events if e.get("action", "initialize") == "initialize"})
        estimate = output_estimate(region.shape, requested, engine)
    if estimate["dense_output_gb"] is None and cfg["limits"]["max_output_gb"] is not None:
        raise ValueError("Estimation disque indisponible : fixer explicitement limits.max_output_gb=null.")
    enforce_budget(estimate, cfg["limits"])
    plan = {"workflow": workflow, "action": cfg["action"], "source_manifest": str(episode.manifest_path),
            "shape_zyx": list(region.shape), "crop": region.metadata(), "engine_name": engine["backend"]["name"],
            "requested_objects": requested, "estimate": estimate, **details}
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "experiment.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(directory / "plan.json", plan)
    print(f"  Moteur={workflow}, region ZYX={region.shape}; {details}", flush=True)
    if estimate["dense_output_gb"] is None:
        print(f"  {estimate['note']} Aucun plafond disque estime applique.", flush=True)
    if cfg["action"] == "plan":
        print("  Plan uniquement : aucun pixel lu et aucun modele charge.", flush=True)
        return plan
    with TiffVolume(episode.image):
        pass
    inputs = directory / "inputs"
    if workflow == "guided_masks":
        config_path = prepare_masks(episode.manifest_path, engine, inputs, region.z,
                                    supports["z"], supports["min_area"], supports["max_objects"], region=region)
        engine = read_document(config_path)
        engine["output_dir"] = str((directory / "run").resolve())
        prepared = read_document(inputs / "preparation.json")
        plan.update(object_count=prepared["objects"],
                    selected_ids=prepared["initial_ids"] + prepared["later_ids"],
                    anchor_z=supports["z"][0], oracle=True)
    else:
        inputs.mkdir()
        if document is not None:
            (inputs / "manifest.yaml").write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        if workflow == "prediction":
            prepared_episode = load_episode(engine["manifest"])
            prompts = load_prompts(prepared_episode, scheduled=engine.get("protocol", {}).get("enabled", False))
            plan.update(object_count=len({p.object_id for p in prompts}),
                        selected_ids=sorted({p.object_id for p in prompts}), anchor_z=prepared_episode.anchor_z)
    (inputs / "config.yaml").write_text(yaml.safe_dump(engine, sort_keys=False), encoding="utf-8")
    write_json(directory / "plan.json", plan)
    return plan
