"""Orchestrateur : les algorithmes restent dans les briques spécialisées."""
from __future__ import annotations
import random
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import yaml
from .backends.factory import build_backend
from .evaluation import evaluate_saved
from .io.export import export_tiffs
from .io.json_utils import read_document, write_json
from .io.manifest import load_episode
from .io.predictions import PredictionStore
from .io.tiff import TiffVolume
from .preprocessing import RGBFrames, fit_window
from .prompts import load_prompts
from .propagation.config import normalize_protocol
from .tracking.mlflow_logger import ExperimentLogger
from .tracking.provenance import file_identity, software_provenance
from .tracking.resources import ResourceMonitor


def run(config: dict) -> Path:
    """Un run = un épisode, un modèle, deux états de propagation indépendants."""
    cfg = dict(config)
    allowed = {"manifest", "output_dir", "seed", "backend", "preprocessing", "prediction", "tracking", "protocol"}
    if set(cfg) - allowed:
        raise ValueError(f"Clés de configuration inconnues : {set(cfg)-allowed}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = Path(cfg.get("output_dir") or f"runs/{stamp}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_status.json").exists() or (out / "predictions").exists():
        raise FileExistsError(f"Résultats déjà présents : {out}. Choisir un nouveau dossier.")
    lock = out / ".funeria.lock"
    with lock.open("x"):
        pass
    write_json(out / "run_status.json", {"status": "running", "started_utc": stamp})
    backend = None
    phases = {}
    monitor = ResourceMonitor()
    try:
        seed = cfg.get("seed", 0)
        protocol = normalize_protocol(cfg.get("protocol"))
        if protocol["enabled"]:
            cfg["protocol"] = protocol
            seed = cfg["seed"] = protocol["seed"]
        random.seed(seed)
        np.random.seed(seed)
        if cfg["backend"]["name"] != "toy":
            import torch
            torch.manual_seed(seed)
        with ExperimentLogger(cfg.get("tracking", {})) as logger:
            with monitor:
                (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                start = time.perf_counter()
                episode = load_episode(cfg["manifest"])
                prompts = load_prompts(episode, scheduled=protocol["enabled"])
                pred_cfg = cfg.get("prediction", {})
                if episode.crop.shape[0] > pred_cfg.get("max_frames", 128):
                    raise ValueError("Épisode trop long pour la limite max_frames configurée.")
                anchor = episode.crop.local_z(episode.anchor_z)
                write_json(out / "manifest_snapshot.json", read_document(episode.manifest_path))
                write_json(out / "prompts_snapshot.json", read_document(episode.prompts_path))
                identities = {"manifest": file_identity(episode.manifest_path),
                              "prompts": file_identity(episode.prompts_path),
                              "image": file_identity(episode.image.path, digest=False)}
                with TiffVolume(episode.image) as reader:
                    window, window_meta = fit_window(reader, episode.crop, cfg["preprocessing"])
                    frames = RGBFrames(reader, episode.crop, window)
                    write_json(out / "preprocessing.json", window_meta)
                    phases["load_and_prepare_s"] = time.perf_counter()-start
                    start = time.perf_counter()
                    backend = build_backend(cfg["backend"])
                    description = backend.describe()
                    phases["model_build_s"] = time.perf_counter()-start
                    ckpt = description.get("checkpoint")
                    if ckpt:
                        identities["checkpoint"] = file_identity(ckpt)
                    write_json(out / "backend.json", description)
                    write_json(out / "provenance.json", {**software_provenance(), "files": identities})
                    start = time.perf_counter()
                    with PredictionStore(out / "predictions", frames.shape,
                                         tuple(sorted({p.object_id for p in prompts})),
                                         pred_cfg.get("logit_threshold", 0.0), pred_cfg.get("save_logits", False),
                                         extra_bytes=int(np.prod(frames.shape)) *
                                         (4 * len({p.object_id for p in prompts}) +
                                          (5 if pred_cfg.get("export_tiff", True) else 0))
                                         if protocol["enabled"] else 0) as store:
                        protocol_meta = {}
                        if protocol["enabled"]:
                            from .propagation.execution import run_protocol
                            protocol_meta = run_protocol(backend, frames, prompts, episode, cfg, store, out)
                        else:
                            for reverse in ([False, True] if anchor > 0 else [False]):
                                stream = backend.propagate(frames, prompts, anchor, reverse)
                                try:
                                    for frame in stream:
                                        if reverse and frame.index == anchor:
                                            continue  # La coupe de support vient de la passe avant.
                                        store.write(frame)
                                finally:
                                    stream.close()
                        store.finish({**episode.crop.metadata(), "episode_id": episode.episode_id,
                                      "specimen_id": episode.specimen_id, "volume_id": episode.volume_id,
                                      "source_shape_zyx": episode.image.shape_zyx, "source_axes": episode.image.axes,
                                      "support_z": [episode.anchor_z], "spacing_zyx": episode.spacing_zyx,
                                      "unit": episode.unit, "backend": description, **protocol_meta})
                    phases["propagation_and_storage_s"] = time.perf_counter()-start
                backend.close()
                backend = None
                start = time.perf_counter()
                metrics = evaluate_saved(episode, out / "predictions", out)
                if protocol["enabled"]:
                    from .propagation.instance_metrics import evaluate_instances
                    evaluate_instances(episode, out / "predictions", out, protocol)
                phases["evaluation_s"] = time.perf_counter()-start
                start = time.perf_counter()
                if pred_cfg.get("export_tiff", True):
                    export_tiffs(out / "predictions")
                phases["export_tiff_s"] = time.perf_counter()-start
            write_json(out / "resources.json", {**monitor.result, "phases": phases})
            write_json(out / "run_status.json", {"status": "completed", "started_utc": stamp})
            logger.log(out, metrics, description)
    except BaseException as exc:
        write_json(out / "run_status.json", {"status": "failed", "exception": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        if backend is not None:
            backend.close()
        write_json(out / "resources.json", {**monitor.result, "phases": phases})
        lock.unlink(missing_ok=True)
    return out
