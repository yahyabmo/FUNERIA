"""U-Net 2.5D léger : probabilité d'os + carte « cœur de fragment » (séparation des os).

Entraînement : python -m funeria.proposer.unet --steps 8000
Les zones R1-R3 (+ marge) sont exclues de la perte ; validation sur des blocs Z tenus à part.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .common import OUT_ROOT, SHAPE, core_map, train_mask_2d, training_slices, volumes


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


class Sampler:
    """Volume normalisé en uint8 en RAM ; patchs 2.5D tirés hors zones de test."""
    def __init__(self, zs, patch, seed=0):
        image, labels = volumes()
        self.image = (np.clip(np.asarray(image) / 235.0, 0, 1) * 255).astype(np.uint8)
        self.labels = np.asarray(labels)
        self.zs, self.patch = list(zs), patch
        self.rng = np.random.default_rng(seed)
        self.masks = {}

    def mask(self, z):
        if z not in self.masks:
            self.masks[z] = train_mask_2d(z)
        return self.masks[z]

    def sample(self):
        p, (h, w) = self.patch, SHAPE[1:]
        while True:
            z = int(self.rng.choice(self.zs))
            y, x = (int(self.rng.integers(0, s - p + 1)) for s in (h, w))
            valid = self.mask(z)[y:y + p, x:x + p]
            lab = self.labels[z, y:y + p, x:x + p]
            if valid.mean() > 0.5 and (lab > 0).mean() > 0.01:
                break
        zs = [min(max(z + d, 0), SHAPE[0] - 1) for d in (-1, 0, 1)]
        img = self.image[zs, y:y + p, x:x + p].astype(np.float32) / 255
        tgt = np.stack([lab > 0, core_map(lab)]).astype(np.float32)
        k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
        arrays = [np.rot90(a, k, axes=(-2, -1)) for a in (img, tgt, valid[None].astype(np.float32))]
        if flip:
            arrays = [a[..., ::-1] for a in arrays]
        img, tgt, valid = (np.ascontiguousarray(a) for a in arrays)
        img = img * self.rng.uniform(0.85, 1.15) + self.rng.normal(0, 0.03)
        return img, tgt, valid

    def batch(self, n):
        items = [self.sample() for _ in range(n)]
        return [torch.from_numpy(np.stack(v)) for v in zip(*items)]


def loss_fn(logits, tgt, valid):
    bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    weight = valid * torch.tensor([1.0, 2.0], device=logits.device)[None, :, None, None]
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
    ph, pw = (-(y1 - y0)) % 16, (-(x1 - x0)) % 16
    zs = list(range(*crop.z)) if zs is None else list(zs)
    out = np.zeros((2, len(zs), *crop.shape[1:]), np.float32)
    model.eval()
    for start in range(0, len(zs), batch):
        chunk = zs[start:start + batch]
        x = np.stack([np.clip(np.stack([np.asarray(image[min(max(z + d, 0), SHAPE[0] - 1), y0:y1, x0:x1])
                                        for d in (-1, 0, 1)]) / 235.0, 0, 1) for z in chunk])
        x = torch.from_numpy(np.pad(x, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")).float()
        with torch.autocast("cuda", dtype=torch.float16):
            prob = torch.sigmoid(model(x.to(device)).float()).cpu().numpy()
        cy, cx = crop.y[0] - y0, crop.x[0] - x0
        out[:, start:start + len(chunk)] = prob[:, :, cy:cy + crop.shape[1],
                                                cx:cx + crop.shape[2]].transpose(1, 0, 2, 3)
    return out


def load(path, device="cuda") -> UNet:
    model = UNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def train(steps=8000, batch=12, patch=256, lr=1e-3, device="cuda", seed=0):
    torch.manual_seed(seed)
    out = OUT_ROOT / "models"
    out.mkdir(parents=True, exist_ok=True)
    _, labels = volumes()
    zs = training_slices(labels)
    val_z = {z for z in zs if (z // 16) % 10 == 3}       # blocs de 16 coupes tenus à part
    train_s = Sampler([z for z in zs if z not in val_z], patch, seed)
    val_s = Sampler(sorted(val_z), patch, seed + 1)
    val = [val_s.batch(batch) for _ in range(8)]
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    scaler = torch.amp.GradScaler()
    best, log, t0 = -1.0, [], time.time()
    for step in range(1, steps + 1):
        model.train()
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
                torch.save(model.state_dict(), out / "unet.pt")
    meta = {"train_slices": len(zs) - len(val_z), "val_slices": len(val_z), "best_val_dice_fg": best,
            "steps": steps, "batch": batch, "patch": patch, "log": log,
            "note": "R1-R3 + marge 16 exclues de la perte ; val = blocs Z (z//16 % 10 == 3)."}
    (out / "unet.json").write_text(json.dumps(meta, indent=1))
    return out / "unet.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    train(args.steps, args.batch)
