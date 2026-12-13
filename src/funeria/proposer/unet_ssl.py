"""Brique 2 : pré-entraînement auto-supervisé du U-Net, et gel des premières couches.

python -m funeria.proposer.unet_ssl --steps 12000          (-> models/ssl_resnet34.pt)
python -m funeria.proposer.unet --arch resnet34 --encoder-weights none --target plein \
       --init runs/proposer640/models/ssl_resnet34.pt

Idée de l'encadrant (11/12) : apprendre d'abord au réseau à quoi ressemble une urne, sans
annotation, en lui faisant reconstruire le scanner à partir d'une version abîmée (blocs
masqués, bruit, flou de contraste) ; puis remplacer la tête qui prédit les pixels par la tête
de segmentation (os, cœur) et affiner sur le GT. Toutes les coupes du volume servent, pas
seulement les coupes annotées, mais toujours hors R1-R3 + marge (`train_mask_2d`) : les zones de
test ne sont vues ni avec ni sans annotation.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from .common import OUT_ROOT, SHAPE, train_mask_2d, volumes

BLOCK = 16          # taille des blocs masqués (pixels)
MASKED = 0.4        # part des blocs masqués


def freeze_encoder(model, stages: int) -> list:
    """Gèle les `stages` premiers étages de l'encodeur ResNet (conv1+bn1, layer1, layer2...).

    Retourne les modules gelés, à remettre en mode eval après chaque `model.train()` pour que
    leurs BatchNorm gardent les statistiques apprises.
    """
    if stages <= 0:
        return []
    enc = model.net.encoder
    groups = [[enc.conv1, enc.bn1], [enc.layer1], [enc.layer2], [enc.layer3], [enc.layer4]]
    frozen = [m for group in groups[:stages] for m in group]
    for m in frozen:
        for p in m.parameters():
            p.requires_grad_(False)
    return frozen


def load_init(model, path) -> int:
    """Copie les poids d'un modèle auto-supervisé, sauf la tête ; retourne le nombre de tenseurs."""
    state = torch.load(path, map_location="cpu")
    own = model.state_dict()
    kept = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape
            and "segmentation_head" not in k and not k.startswith("head.")}
    model.load_state_dict(kept, strict=False)
    return len(kept)


class ImageSampler:
    """Patchs 2.5D de scanner seul, sur toutes les coupes, hors zones de test."""

    def __init__(self, patch, seed=0, context=1):
        image = volumes()[0]
        self.image = (np.clip(np.asarray(image) / 235.0, 0, 1) * 255).astype(np.uint8)
        self.patch, self.context = patch, context
        self.rng = np.random.default_rng(seed)
        self.masks = {}

    def sample(self):
        p, (h, w) = self.patch, SHAPE[1:]
        while True:
            z = int(self.rng.integers(self.context, SHAPE[0] - self.context))
            y, x = (int(self.rng.integers(0, s - p + 1)) for s in (h, w))
            if z not in self.masks:
                self.masks[z] = train_mask_2d(z)
            img = self.image[z - self.context:z + self.context + 1, y:y + p, x:x + p]
            if self.masks[z][y:y + p, x:x + p].all() and img[self.context].mean() > 40:
                break                               # urne, pas l'air autour
        img = img.astype(np.float32) / 255
        k = int(self.rng.integers(4))
        img = np.ascontiguousarray(np.rot90(img, k, axes=(-2, -1)))
        keep = self.rng.random((p // BLOCK, p // BLOCK)) >= MASKED
        keep = np.kron(keep, np.ones((BLOCK, BLOCK)))[None].astype(np.float32)
        noisy = img * self.rng.uniform(0.8, 1.2) + self.rng.normal(0, 0.05, img.shape)
        return (noisy * keep).astype(np.float32), img, 1 - keep

    def batch(self, n):
        return [torch.from_numpy(np.stack(v)) for v in zip(*[self.sample() for _ in range(n)])]


def pretrain(steps=12000, batch=12, patch=256, lr=1e-3, device="cuda", arch="resnet34", seed=0):
    from .unet import PretrainedUNet, UNet
    torch.manual_seed(seed)
    model = (UNet(3, 3) if arch == "unet" else PretrainedUNet(arch, None, cout=3)).to(device)
    model.context = 1
    sampler = ImageSampler(patch, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    name, log, t0 = f"ssl_{arch}", [], time.time()
    for step in range(1, steps + 1):
        model.train()
        noisy, clean, hidden = (t.to(device) for t in sampler.batch(batch))
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(noisy)
        err = (out.float() - clean).abs()
        loss = err.mean() + 2 * (err * hidden).sum() / hidden.sum().clamp(min=1) / 3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            log.append({"step": step, "loss": float(loss), "minutes": (time.time() - t0) / 60})
            print(log[-1], flush=True)
    out_dir = OUT_ROOT / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / f"{name}.pt")
    meta = {"arch": arch, "steps": steps, "batch": batch, "patch": patch, "lr": lr, "ssl": True,
            "masked": MASKED, "block": BLOCK, "log": log,
            "note": "Reconstruction du scanner (blocs masqués + bruit), toutes coupes hors R1-R3."}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return out_dir / f"{name}.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--arch", default="resnet34")
    args = parser.parse_args()
    print(pretrain(args.steps, arch=args.arch))
