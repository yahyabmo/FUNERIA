"""Configuration -> manifeste et prompts enregistrés -> configuration du runner."""
from __future__ import annotations
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import yaml
from ..io.json_utils import write_json
from ..io.manifest import load_episode
from ..io.tiff import TiffVolume
from ..prompts import load_prompts
from .annotation import prepare_annotation
from .engine import engine_config, output_estimate, enforce_budget
from .source import build_context
from .supports import generate_supports
from .temporal_supports import generate_temporal_supports


def prepare_case(cfg: dict, cwd: Path, directory: Path, cache: dict | None = None) -> dict:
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
