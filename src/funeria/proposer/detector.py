"""Détecteur de boîtes 2D (Faster R-CNN torchvision, pré-entraîné COCO) sur coupes 2.5D.

Entraînement : python -m funeria.proposer.detector --steps 4000
Tuiles tirées entièrement hors de R1-R3 (+ marge) ; une boîte par label GT de la coupe.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from .common import OUT_ROOT, SHAPE, label_boxes, train_mask_2d, training_slices, volumes

TILE = 320


def build(pretrained=True):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    weights = "DEFAULT" if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=640, max_size=800,
                                       box_detections_per_img=200, box_score_thresh=0.05)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, 2)
    return model


class TileSampler:
    def __init__(self, zs, seed=0):
        image, labels = volumes()
        self.image = (np.clip(np.asarray(image) / 235.0, 0, 1) * 255).astype(np.uint8)
        self.labels = np.asarray(labels)
        self.zs, self.rng = list(zs), np.random.default_rng(seed)

    def sample(self):
        h, w = SHAPE[1:]
        while True:
            z = int(self.rng.choice(self.zs))
            y, x = (int(self.rng.integers(0, s - TILE + 1)) for s in (h, w))
            if not train_mask_2d(z)[y:y + TILE, x:x + TILE].all():
                continue
            boxes = label_boxes(self.labels[z, y:y + TILE, x:x + TILE])
            if boxes:
                break
        zs = [min(max(z + d, 0), SHAPE[0] - 1) for d in (-1, 0, 1)]
        img = self.image[zs, y:y + TILE, x:x + TILE].astype(np.float32) / 255
        b = np.stack([box for _, box in boxes])
        if self.rng.integers(2):
            img = img[..., ::-1]
            b[:, [0, 2]] = TILE - 1 - b[:, [2, 0]]
        if self.rng.integers(2):
            img = img[..., ::-1, :]
            b[:, [1, 3]] = TILE - 1 - b[:, [3, 1]]
        b[:, 2:] += 1                                   # torchvision : x1/y1 exclusifs
        target = {"boxes": torch.from_numpy(b.copy()),
                  "labels": torch.ones(len(b), dtype=torch.int64)}
        return torch.from_numpy(np.ascontiguousarray(img)), target


@torch.no_grad()
def detect_region(model, image, crop, context=32, device="cuda", score=0.5) -> list[tuple]:
    """[(z_local, [x0, y0, x1, y1] locaux, score)] sur toutes les coupes du crop."""
    y0, y1 = max(0, crop.y[0] - context), min(SHAPE[1], crop.y[1] + context)
    x0, x1 = max(0, crop.x[0] - context), min(SHAPE[2], crop.x[1] + context)
    model.eval()
    out = []
    for z in range(*crop.z):
        zs = [min(max(z + d, 0), SHAPE[0] - 1) for d in (-1, 0, 1)]
        img = np.clip(np.stack([np.asarray(image[k, y0:y1, x0:x1]) for k in zs]) / 235.0, 0, 1)
        pred = model([torch.from_numpy(img).float().to(device)])[0]
        for box, s in zip(pred["boxes"].cpu().numpy(), pred["scores"].cpu().numpy()):
            if s < score:
                continue
            bx = box - np.array([crop.x[0] - x0, crop.y[0] - y0] * 2, np.float32)
            bx[2:] -= 1
            bx[[0, 2]] = np.clip(bx[[0, 2]], 0, crop.shape[2] - 1)
            bx[[1, 3]] = np.clip(bx[[1, 3]], 0, crop.shape[1] - 1)
            if bx[2] - bx[0] >= 3 and bx[3] - bx[1] >= 3:
                out.append((z - crop.z[0], bx, float(s)))
    return out


def load(path, device="cuda"):
    model = build(pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def train(steps=4000, batch=4, lr=0.01, device="cuda", seed=0):
    torch.manual_seed(seed)
    out = OUT_ROOT / "models"
    out.mkdir(parents=True, exist_ok=True)
    _, labels = volumes()
    zs = training_slices(labels)
    sampler = TileSampler(zs, seed)
    model = build().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    log, t0 = [], time.time()
    model.train()
    for step in range(1, steps + 1):
        items = [sampler.sample() for _ in range(batch)]
        imgs = [i.to(device) for i, _ in items]
        targets = [{k: v.to(device) for k, v in t.items()} for _, t in items]
        losses = model(imgs, targets)
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            log.append({"step": step, "loss": float(loss), "minutes": (time.time() - t0) / 60,
                        **{k: float(v) for k, v in losses.items()}})
            print(log[-1], flush=True)
    torch.save(model.state_dict(), out / "detector.pt")
    meta = {"train_slices": len(zs), "steps": steps, "batch": batch, "tile": TILE, "log": log,
            "note": "Tuiles entièrement hors R1-R3 + marge 16 ; une boîte par label (aire >= 50 px)."}
    (out / "detector.json").write_text(json.dumps(meta, indent=1))
    return out / "detector.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    train(args.steps, args.batch)
