"""Options explicites et communes aux campagnes et au runner."""
from copy import deepcopy


DEFAULTS = {
    "enabled": False, "initialization": "existing", "oracle": False,
    "persistent_instances": False, "direction": "bidirectional", "method": "memory",
    "corrections": "none", "budget": 0, "period": 5, "seed": 0,
    "holdout_z": [], "responses": None, "cycle_distance": 0, "cycle_stride": 5,
    "cycle_max_pairs": 20, "instance_iou": 0.1, "small_z": 5,
    "assd_max_voxels": 8_000_000,
}


def normalize_protocol(data: dict | None) -> dict:
    if data is not None and not isinstance(data, dict):
        raise ValueError("protocol doit être un mapping.")
    cfg = deepcopy(DEFAULTS)
    if data:
        if set(data) - set(cfg):
            raise ValueError(f"Options protocol inconnues : {set(data) - set(cfg)}")
        cfg.update(deepcopy(data))
    for key in ("enabled", "oracle", "persistent_instances"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"protocol.{key} doit être booléen.")
    for key, choices in {
        "initialization": ("existing", "first", "representative", "per_object_max"),
        "direction": ("forward", "backward", "bidirectional"),
        "method": ("memory", "copy"),
        "corrections": ("none", "periodic", "random", "adaptive_area", "adaptive_cycle"),
    }.items():
        if cfg[key] not in choices:
            raise ValueError(f"protocol.{key} doit appartenir à {choices}.")
    for key in ("budget", "seed", "cycle_distance", "period", "cycle_stride",
                "cycle_max_pairs", "small_z", "assd_max_voxels"):
        minimum = 0 if key in ("budget", "seed", "cycle_distance") else 1
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f"protocol.{key} doit être un entier >= {minimum}.")
    if cfg["seed"] >= 2**32:
        raise ValueError("protocol.seed doit être < 2**32.")
    if type(cfg["instance_iou"]) not in (float, int) or not 0 < cfg["instance_iou"] <= 1:
        raise ValueError("protocol.instance_iou doit être dans ]0,1].")
    zs = cfg["holdout_z"]
    if not isinstance(zs, list) or any(type(z) is not int or z < 0 for z in zs) or len(zs) != len(set(zs)):
        raise ValueError("protocol.holdout_z : indices globaux entiers distincts requis.")
    if cfg["responses"] is not None and not isinstance(cfg["responses"], str):
        raise ValueError("protocol.responses doit être un chemin JSON ou null.")
    if not cfg["enabled"]:
        return cfg
    if cfg["initialization"] != "existing" and not (cfg["oracle"] and cfg["persistent_instances"]):
        raise ValueError("Initialisation par GT : oracle=true et persistent_instances=true requis.")
    if cfg["corrections"] == "none" and cfg["budget"] != 0:
        raise ValueError("corrections=none exige budget=0.")
    if cfg["corrections"] != "none":
        if cfg["budget"] == 0 or not zs:
            raise ValueError("Corrections : budget positif et holdout_z fixe non vide requis.")
        if not cfg["oracle"] and not cfg["responses"]:
            raise ValueError("Corrections : fournir responses (annotations humaines) ou oracle=true.")
        if cfg["oracle"] and not cfg["persistent_instances"]:
            raise ValueError("Réponses oracle : persistent_instances=true requis.")
    if cfg["corrections"] == "adaptive_cycle" and cfg["cycle_distance"] == 0:
        raise ValueError("adaptive_cycle exige cycle_distance > 0.")
    return cfg
