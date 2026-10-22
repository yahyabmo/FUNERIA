"""Brique LoRA testable. Ce fichier n'est PAS une boucle d'entraînement de SAM."""
from __future__ import annotations
import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8, dropout: float = 0.0):
        super().__init__()
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("Rang, alpha ou dropout LoRA invalides.")
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, float(alpha)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):
        # Interface compatible avec des modules qui consultent poids/biais.
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        delta = torch.nn.functional.linear(self.dropout(x), self.A)
        delta = torch.nn.functional.linear(delta, self.B)
        return self.base(x) + delta * (self.alpha / self.rank)


def inject_lora(model: nn.Module, suffixes: tuple[str, ...], rank=4, alpha=8, dropout=0.0) -> list[str]:
    """Choisir explicitement les suffixes. Aucune couche correspondante -> erreur."""
    targets = [(name, layer) for name, layer in model.named_modules()
               if name and isinstance(layer, nn.Linear) and any(name.endswith(s) for s in suffixes)]
    if not targets:
        raise ValueError(f"Aucune couche Linear ne correspond aux suffixes {suffixes}")
    model.requires_grad_(False)
    for name, layer in targets:
        parent_path, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child, LoRALinear(layer, rank, alpha, dropout))
    return [name for name, _ in targets]
