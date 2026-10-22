"""Sauvegarde des seuls adaptateurs, avec identité explicite du modèle de base."""
from __future__ import annotations
from pathlib import Path
import torch
from .lora import LoRALinear


def save_adapters(model, path: str | Path, base_id: str) -> None:
    if not base_id or Path(path).exists():
        raise ValueError("base_id requis et chemin de sortie neuf requis.")
    modules = {name: {"rank": m.rank, "alpha": m.alpha,
                      "A": m.A.detach().cpu(), "B": m.B.detach().cpu()}
               for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    if not modules:
        raise ValueError("Aucun adaptateur à sauvegarder.")
    torch.save({"format_version": 1, "base_id": base_id, "modules": modules}, path)


def load_adapters(model, path: str | Path, expected_base_id: str) -> None:
    pack = torch.load(path, map_location="cpu", weights_only=True)
    if pack.get("format_version") != 1 or pack.get("base_id") != expected_base_id:
        raise ValueError("Format ou identité du modèle de base incompatible.")
    modules = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    if set(modules) != set(pack["modules"]):
        raise ValueError("Ensemble de couches LoRA incompatible (manquantes ou supplémentaires).")
    for name, layer in modules.items():
        data = pack["modules"][name]
        if data["rank"] != layer.rank or data["alpha"] != layer.alpha:
            raise ValueError(f"Rang/alpha incompatibles : {name}")
        for key in ("A", "B"):
            if data[key].shape != getattr(layer, key).shape or not torch.isfinite(data[key]).all():
                raise ValueError(f"Tenseur invalide : {name}.{key}")
    with torch.no_grad():
        for name, layer in modules.items():
            layer.A.copy_(pack["modules"][name]["A"])
            layer.B.copy_(pack["modules"][name]["B"])
