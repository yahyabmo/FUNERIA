"""Brique 3 : LoRA sur SAM2.1 b+ (coupe + boîte -> os plein), puis branchement dans le pipeline.

python -m funeria.proposer.sam2_lora --place decodeur          (-> models/lora_decodeur.pt)
python -m funeria.proposer.run_stride ... --lora runs/proposer640/models/lora_decodeur.pt

LoRA ajoute à certaines couches linéaires deux petites matrices apprises (rang 8) ; les poids
d'origine de SAM2 ne bougent pas. Trois endroits, à comparer (question de l'encadrant, 11/12) :
- decodeur : attention du décodeur de masque (q_proj, v_proj), peu de paramètres ;
- encodeur : attention de l'encodeur d'image Hiera (attn.qkv), qui voit le scanner ;
- les_deux.
Apprentissage coupe par coupe sur `sam2_lora_data` (hors R1-R3), même entrée que le pipeline
(RGB8, PIL bicubique 1024, normalisation ImageNet, boîte = 2 points labels 2 et 3). À
l'utilisation, les mêmes couches sont remplacées dans le SAM2 vidéo : la propagation passe par
le même encodeur et le même décodeur, la mémoire n'est pas modifiée.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from ..interactive.volumes import ROOT
from ..training.lora import inject_lora
from .common import OUT_ROOT

CKPT = ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
PLACES = {"decodeur": [("sam_mask_decoder", ("q_proj", "v_proj"))],
          "encodeur": [("image_encoder", ("attn.qkv",))],
          "les_deux": [("sam_mask_decoder", ("q_proj", "v_proj")), ("image_encoder", ("attn.qkv",))]}
MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
FEAT_SIZES = [(256, 256), (128, 128), (64, 64)]
SIZE, IMG = 320, 1024


def attach(model, place: str, rank: int = 8, alpha: float = 16) -> list[str]:
    model.requires_grad_(False)
    names = []
    for sub, suffixes in PLACES[place]:
        names += [f"{sub}.{n}" for n in inject_lora(getattr(model, sub), suffixes, rank, alpha)]
    return names


def lora_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


def load_lora(model, path) -> int:
    """Remplace les couches et charge les matrices LoRA (modèle image ou vidéo)."""
    meta = json.loads(Path(path).with_suffix(".json").read_text())
    attach(model, meta["place"], meta["rank"], meta["alpha"])
    state = torch.load(path, map_location="cpu")
    missing = [k for k in lora_state(model) if k not in state]
    if missing:
        raise ValueError(f"Matrices LoRA absentes du fichier : {missing[:3]}")
    model.load_state_dict(state, strict=False)
    return len(state)


def to_tensor(frame: np.ndarray) -> torch.Tensor:
    from PIL import Image
    rgb = np.repeat(frame[..., None], 3, -1)
    arr = np.array(Image.fromarray(rgb).resize((IMG, IMG), Image.Resampling.BICUBIC), np.float32)
    return (torch.from_numpy(arr / 255.0).permute(2, 0, 1) - MEAN) / STD


def predict(model, imgs, boxes, train_encoder: bool):
    """Logits basse résolution (256 × 256) : une liste par image, [K, 256, 256]."""
    with torch.set_grad_enabled(train_encoder and torch.is_grad_enabled()):
        out = model.forward_image(imgs)
        _, feats, _, _ = model._prepare_backbone_features(out)
    if model.directly_add_no_mem_embed:
        feats[-1] = feats[-1] + model.no_mem_embed
    n = imgs.shape[0]
    feats = [f.permute(1, 2, 0).view(n, -1, *s) for f, s in zip(feats[::-1], FEAT_SIZES[::-1])][::-1]
    pe = model.sam_prompt_encoder.get_dense_pe()
    logits = []
    for b, box in enumerate(boxes):
        labels = torch.tensor([[2, 3]], device=box.device).repeat(len(box), 1)
        sparse, dense = model.sam_prompt_encoder(points=(box.view(-1, 2, 2), labels), boxes=None, masks=None)
        low = model.sam_mask_decoder(image_embeddings=feats[-1][b:b + 1], image_pe=pe,
                                     sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                     multimask_output=False, repeat_image=True,
                                     high_res_features=[f[b:b + 1] for f in feats[:-1]])[0]
        logits.append(low[:, 0])
    return logits


class Data:
    def __init__(self, path, seed=0):
        d = np.load(path)
        self.frames, self.masks, self.val = d["frames"], d["masks"], d["val"]
        p = d["prompts"]
        self.by_frame = {k: p[p[:, 0] == k] for k in np.unique(p[:, 0]).astype(int)}
        self.train = [k for k in self.by_frame if not self.val[k]]
        self.valid = [k for k in self.by_frame if self.val[k]]
        self.rng = np.random.default_rng(seed)

    def item(self, k, cap, augment):
        rows = self.by_frame[k]
        if len(rows) > cap:
            rows = rows[self.rng.choice(len(rows), cap, replace=False)]
        frame, lab = self.frames[k], self.masks[k]
        boxes = rows[:, 1:5].copy()
        if augment and self.rng.random() < 0.5:                    # miroir gauche-droite
            frame, lab = frame[:, ::-1], lab[:, ::-1]
            boxes[:, [0, 2]] = SIZE - 1 - boxes[:, [2, 0]]
        if augment and self.rng.random() < 0.5:                    # miroir haut-bas
            frame, lab = frame[::-1], lab[::-1]
            boxes[:, [1, 3]] = SIZE - 1 - boxes[:, [3, 1]]
        target = np.stack([lab == g for g in rows[:, 5].astype(int)]).astype(np.float32)
        target = F.interpolate(torch.from_numpy(target)[:, None], size=256, mode="area")[:, 0]
        box = torch.from_numpy(boxes * (IMG / SIZE)).float()
        return to_tensor(np.ascontiguousarray(frame)), box, target, torch.from_numpy(rows[:, 6])


def loss_fn(logit, target):
    bce = F.binary_cross_entropy_with_logits(logit, target)
    prob = torch.sigmoid(logit)
    dice = 1 - (2 * (prob * target).sum((1, 2)) + 1) / (prob.sum((1, 2)) + target.sum((1, 2)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def evaluate(model, data, frames, train_encoder, device):
    """IoU moyenne masque / os cible, séparée selon l'origine de la boîte (U-Net, GT décalée)."""
    scores = {0: [], 1: []}
    for k in frames:
        img, box, target, src = data.item(k, 32, False)
        logit = predict(model, img[None].to(device), [box.to(device)], train_encoder)[0].float()
        pred, ref = logit > 0, target.to(device) > 0.5
        iou = (pred & ref).sum((1, 2)) / (pred | ref).sum((1, 2)).clamp(min=1)
        for s, v in zip(src.tolist(), iou.tolist()):
            scores[int(s)].append(v)
    return {"iou_boites_unet": float(np.mean(scores[0])), "iou_boites_gt": float(np.mean(scores[1]))}


def train(place, steps=2000, batch=4, cap=8, lr=2e-4, rank=8, target="plein", seed=0, device="cuda"):
    from sam2.build_sam import build_sam2
    torch.manual_seed(seed)
    data = Data(OUT_ROOT / f"lora_data_{target}.npz", seed)
    model = build_sam2(CONFIG, str(CKPT), device=device, apply_postprocessing=False)
    layers = attach(model, place, rank, 2 * rank)
    enc = place != "decodeur"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    valid = data.valid[:120]
    base = evaluate(model, data, valid, enc, device)
    print("SAM2 de base", base, f"{sum(p.numel() for p in params)} paramètres LoRA", flush=True)
    name = f"lora_{place}" + ("" if target == "plein" else "_brut") + (f"_s{seed}" if seed else "")
    best, log, t0 = -1.0, [], time.time()
    for step in range(1, steps + 1):
        items = [data.item(int(data.rng.choice(data.train)), cap, True) for _ in range(batch)]
        imgs = torch.stack([i[0] for i in items]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = predict(model, imgs, [i[1].to(device) for i in items], enc)
        loss = sum(loss_fn(lg.float(), i[2].to(device)) for lg, i in zip(logits, items)) / batch
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            row = {"step": step, "loss": float(loss), **evaluate(model, data, valid, enc, device),
                   "minutes": round((time.time() - t0) / 60, 1)}
            log.append(row)
            print(row, flush=True)
            if row["iou_boites_unet"] > best:
                best = row["iou_boites_unet"]
                torch.save(lora_state(model), OUT_ROOT / "models" / f"{name}.pt")
    meta = {"place": place, "rank": rank, "alpha": 2 * rank, "target": target, "seed": seed,
            "steps": steps, "batch": batch, "prompts_par_coupe": cap, "lr": lr,
            "couches": len(layers), "parametres": sum(p.numel() for p in params),
            "sam2_de_base": base, "meilleure_iou_boites_unet": best, "log": log,
            "note": "Coupes hors R1-R3 + marge ; validation sur les blocs z // 16 % 10 == 3."}
    (OUT_ROOT / "models" / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return OUT_ROOT / "models" / f"{name}.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--place", choices=list(PLACES), default="decodeur")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--target", choices=("plein", "brut"), default="plein")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(train(args.place, args.steps, rank=args.rank, lr=args.lr, target=args.target, seed=args.seed))
