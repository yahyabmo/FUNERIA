"""Perte supervisée masquée à utiliser dans un futur forward différentiable."""
import torch
import torch.nn.functional as F


def masked_bce_dice(logits, target, valid):
    if logits.shape != target.shape or valid.shape != target.shape or valid.dtype != torch.bool:
        raise ValueError("Logits, cible et validité doivent avoir la même forme ; valid doit être booléen.")
    if not bool(valid.any()):
        raise ValueError("Aucun voxel supervisé dans ce batch.")
    l, y = logits[valid], target[valid].to(logits.dtype)
    if not torch.isfinite(l).all() or not torch.isin(y, y.new_tensor([0, 1])).all():
        raise ValueError("Logits finis et cible binaire requis.")
    p = l.sigmoid()
    dice_loss = 1 - (2*(p*y).sum()+1e-6)/(p.sum()+y.sum()+1e-6)
    return F.binary_cross_entropy_with_logits(l, y) + dice_loss
