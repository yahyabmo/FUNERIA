"""U-Net 2.5D léger : probabilité d'os + carte « cœur de fragment » (séparation des os).

Entraînement : python -m funeria.proposer.unet --steps 8000
               python -m funeria.proposer.unet --arch resnet34 --steps 12000   (option B)
Les zones R1-R3 (+ marge) sont exclues de la perte ; validation sur des blocs Z tenus à part.
`--arch unet` : U-Net léger d'origine, appris de zéro. Sinon, U-Net de segmentation_models_pytorch
dont l'encodeur (resnet34, resnet50, vgg16_bn...) part des poids ImageNet (`--encoder-weights none`
pour le même réseau appris de zéro, en témoin). L'architecture est notée dans <nom>.json.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .common import OUT_ROOT, SHAPE, training_slices, volumes
from .unet_data import Sampler


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, cin=3, cout=2, width=32, depth=4):
        super().__init__()
        chans = [width * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([block(cin, chans[0])] +
                                  [block(chans[i], chans[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(chans[i] * 2, chans[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chans[0], cout, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), skip], 1))
        return self.head(x)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedUNet(nn.Module):
    """U-Net à encodeur pré-entraîné ; entrée [0, 1] (z-1, z, z+1) normalisée comme ImageNet."""

    def __init__(self, encoder="resnet34", weights="imagenet", cout=2, cin=3):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=cin, classes=cout)
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if cin == 3 else ((0.45,) * cin, (0.225,) * cin)
        self.register_buffer("mean", torch.tensor(mean).view(1, cin, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, cin, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build(arch="unet", weights="imagenet", context=1, cout=2) -> nn.Module:
    """`context` : coupes voisines de part et d'autre (entrée de 2 * context + 1 canaux).
    `cout` : 2 (os, cœur) ou 3 (os, cœur, frontière entre os)."""
    cin = 2 * context + 1
    model = UNet(cin, cout) if arch == "unet" else PretrainedUNet(
        arch, None if weights in (None, "none") else weights, cout=cout, cin=cin)
    model.context, model.cout = context, cout
    return model


def loss_fn(logits, tgt, valid):
    bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    weight = valid * torch.tensor([1.0, 2.0, 4.0][:logits.shape[1]],
                                  device=logits.device)[None, :, None, None]
    bce = (bce * weight).sum() / weight.sum().clamp(min=1)
    prob = torch.sigmoid(logits[:, 0:1]) * valid
    inter = (prob * tgt[:, 0:1]).sum()
    dice = 1 - 2 * inter / (prob.sum() + (tgt[:, 0:1] * valid).sum() + 1)
    return bce + dice


@torch.no_grad()
def predict_region(model, image, crop, context=32, device="cuda", batch=8, zs=None) -> np.ndarray:
    """Probabilités [2, Z, Y, X] (os, cœur de fragment) sur le crop, avec contexte XY.

    `zs` : coupes globales à prédire (par défaut toutes celles du crop) ; l'axe Z suit cet ordre.
    """
    y0, y1 = max(0, crop.y[0] - context), min(SHAPE[1], crop.y[1] + context)
    x0, x1 = max(0, crop.x[0] - context), min(SHAPE[2], crop.x[1] + context)
    ph, pw = (-(y1 - y0)) % 32, (-(x1 - x0)) % 32      # 32 : 5 réductions pour les ResNet
    zs = list(range(*crop.z)) if zs is None else list(zs)
    c = getattr(model, "context", 1)
    offsets = range(-c, c + 1)
    out = np.zeros((getattr(model, "cout", 2), len(zs), *crop.shape[1:]), np.float32)
    model.eval()
    for start in range(0, len(zs), batch):
        chunk = zs[start:start + batch]
        x = np.stack([np.clip(np.stack([np.asarray(image[min(max(z + d, 0), SHAPE[0] - 1), y0:y1, x0:x1])
                                        for d in offsets]) / 235.0, 0, 1) for z in chunk])
        x = torch.from_numpy(np.pad(x, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")).float()
        with torch.autocast("cuda", dtype=torch.float16):
            prob = torch.sigmoid(model(x.to(device)).float()).cpu().numpy()
        cy, cx = crop.y[0] - y0, crop.x[0] - x0
        out[:, start:start + len(chunk)] = prob[:, :, cy:cy + crop.shape[1],
                                                cx:cx + crop.shape[2]].transpose(1, 0, 2, 3)
    return out


def load(path, device="cuda") -> nn.Module:
    """Recharge un modèle ; l'architecture est lue dans le .json voisin (défaut : U-Net léger)."""
    from pathlib import Path
    meta_path = Path(path).with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    model = build(meta.get("arch", "unet"), "none", meta.get("context", 1),
                  meta.get("cout", 2)).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def train(steps=8000, batch=12, patch=256, lr=1e-3, device="cuda", seed=0, arch="unet",
          weights="imagenet", name=None, target="brut", context=1, aug="leger", init=None, freeze=0,
          frontiere=False):
    torch.manual_seed(seed)
    out = OUT_ROOT / "models"
    out.mkdir(parents=True, exist_ok=True)
    _, labels = volumes()
    zs = training_slices(labels)
    val_z = {z for z in zs if (z // 16) % 10 == 3}       # blocs de 16 coupes tenus à part
    train_s = Sampler([z for z in zs if z not in val_z], patch, seed, target, context, aug, frontiere)
    val_s = Sampler(sorted(val_z), patch, seed + 1, target, context, frontiere=frontiere)
    val = [val_s.batch(batch) for _ in range(8)]
    model = build(arch, weights, context, 3 if frontiere else 2).to(device)
    from .unet_ssl import freeze_encoder, load_init
    if init:                                      # pré-entraînement auto-supervisé (unet_ssl)
        print("Poids initiaux :", init, load_init(model, init), "tenseurs", flush=True)
    frozen = freeze_encoder(model, freeze)
    name = name or ("unet" if arch == "unet" else f"unet_{arch}_{weights or 'none'}")
    if target == "plein" and "_plein" not in name:
        name += "_plein"
    for flag, suffix in ((aug == "fort", "_aug"), (init, "_ssl"), (freeze, f"_gel{freeze}"), (frontiere, "_front")):
        name += suffix if flag and suffix not in name else ""
    if seed and not name.endswith(f"_s{seed}"):
        name += f"_s{seed}"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    scaler = torch.amp.GradScaler()
    best, log, t0 = -1.0, [], time.time()
    for step in range(1, steps + 1):
        model.train()
        for m in frozen:
            m.eval()
        img, tgt, valid = (t.to(device) for t in train_s.batch(batch))
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(img)
        loss = loss_fn(logits.float(), tgt, valid)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            inter = total = 0.0
            with torch.no_grad():
                for img, tgt, valid in val:
                    pred = (model(img.to(device)).float()[:, 0:1] > 0).float() * valid.to(device)
                    ref = tgt[:, 0:1].to(device) * valid.to(device)
                    inter += float((pred * ref).sum())
                    total += float(pred.sum() + ref.sum())
            dice = 2 * inter / max(total, 1)
            log.append({"step": step, "loss": float(loss), "val_dice_fg": dice,
                        "minutes": (time.time() - t0) / 60})
            print(log[-1], flush=True)
            if dice > best:
                best = dice
                torch.save(model.state_dict(), out / f"{name}.pt")
    meta = {"train_slices": len(zs) - len(val_z), "val_slices": len(val_z), "best_val_dice_fg": best,
            "steps": steps, "batch": batch, "patch": patch, "lr": lr, "arch": arch, "seed": seed,
            "encoder_weights": None if arch == "unet" else weights, "target": target, "context": context,
            "aug": aug, "init": str(init) if init else None, "freeze": freeze,
            "cout": 3 if frontiere else 2,
            "log": log,
            "note": "R1-R3 + marge 16 exclues de la perte ; val = blocs Z (z//16 % 10 == 3)."}
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return out / f"{name}.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--arch", default="unet", help="unet (léger, de zéro) ou un encodeur "
                                                       "smp : resnet34, resnet50, vgg16_bn...")
    parser.add_argument("--encoder-weights", default="imagenet", help="imagenet ou none")
    parser.add_argument("--name", help="nom du modèle dans runs/proposer640/models/")
    parser.add_argument("--seed", type=int, default=0, help="graine (≠ 0 : ajoutée au nom)")
    parser.add_argument("--target", choices=("brut", "plein"), default="brut",
                        help="GT d'entraînement : brut (os ajourés) ou plein (solid_volume)")
    parser.add_argument("--context", type=int, default=1, help="coupes voisines de chaque côté")
    parser.add_argument("--aug", choices=("leger", "fort"), default="leger",
                        help="fort : rotation quelconque, gamma, gain, bruit (sans élastique)")
    parser.add_argument("--init", help="poids auto-supervisés (unet_ssl) pour l'encodeur-décodeur")
    parser.add_argument("--freeze", type=int, default=0, help="étages de l'encodeur gelés")
    parser.add_argument("--frontiere", action="store_true", help="3e sortie : frontière entre os")
    args = parser.parse_args()
    train(args.steps, args.batch, lr=args.lr, arch=args.arch, weights=args.encoder_weights,
          name=args.name, seed=args.seed, target=args.target, context=args.context,
          aug=args.aug, init=args.init, freeze=args.freeze, frontiere=args.frontiere)
