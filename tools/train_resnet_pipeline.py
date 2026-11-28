"""One-process ResNet18-UNet pipeline: frozen -> fine-tune -> all-5000.

Keeps the DirectML device alive across stages, so only one reboot is needed.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

CAND = Path(
    r"C:\Users\liao\Desktop\Machine Learning (1105)\group5_repo"
    r"\experiments\phase6\submission_candidate"
)
sys.path.insert(0, str(CAND))
sys.path.insert(0, r"C:\Users\liao\Desktop\Machine Learning (1105)")

from project import CachedMaskDataset  # noqa: E402
from resnet_unet import ResNet18UNet  # noqa: E402

CACHE = CAND / "cache256"
SPLIT = CAND / "split.json"
OUT = Path(r"C:\Users\liao\Desktop\Machine Learning (1105)\runs\resnet_pipeline")
PRETRAINED = Path(r"C:\Users\liao\Desktop\Machine Learning (1105)\resnet18.pth")


def manual_bce(logits, target, pos_weight):
    probability = logits.sigmoid()
    positive = -pos_weight * target * probability.clamp_min(1e-6).log()
    negative = -(1 - target) * (1 - probability).clamp_min(1e-6).log()
    return (positive + negative).mean()


def train_epoch(model, loader, device, optimizer, weight):
    model.train()
    total = 0.0
    for images, truth in loader:
        images, truth = images.to(device), truth.to(device)
        optimizer.zero_grad()
        logits = model(images)
        probabilities = logits.sigmoid().flatten(1)
        target = truth.flatten(1)
        overlap = (probabilities * target).sum(dim=1)
        dice = (2 * overlap + 1) / (probabilities.sum(1) + target.sum(1) + 1)
        loss = manual_bce(logits, truth, weight) + 1 - dice.mean()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


def validate(model, loader, device, weight):
    model.eval()
    loss_sum = 0.0
    tp = fp = fn = 0
    with torch.no_grad():
        for images, truth in loader:
            images, truth = images.to(device), truth.to(device)
            logits = model(images)
            loss_sum += manual_bce(logits, truth, weight).item() * len(images)
            guess = logits >= 0
            actual = truth.bool()
            tp += int((guess & actual).sum().item())
            fp += int((guess & ~actual).sum().item())
            fn += int((~guess & actual).sum().item())
    union = tp + fp + fn
    return loss_sum / len(loader.dataset), tp / union if union else 1.0


def save_cpu(model, path: Path):
    cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"model_state": cpu_state, "image_size": 256, "arch": "resnet18_unet"}, path)


def encoder_parameters(model):
    modules = (model.stem, model.layer1, model.layer2, model.layer3, model.layer4)
    return [p for module in modules for p in module.parameters()]


def decoder_parameters(model):
    modules = (model.dec4, model.dec3, model.dec2, model.dec1, model.head)
    return [p for module in modules for p in module.parameters()]


def main() -> None:
    import torch_directml

    device = torch_directml.device(0)
    torch.manual_seed(5489)

    index = pd.read_csv(CACHE / "images.csv", dtype={"ID": str})
    rows = {identifier: i for i, identifier in enumerate(index.ID)}
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    train_set = CachedMaskDataset(CACHE, [rows[i] for i in split["train"]])
    val_set = CachedMaskDataset(CACHE, [rows[i] for i in split["validation"]])
    all_set = CachedMaskDataset(CACHE, list(range(len(index))))

    foreground = sum(np.count_nonzero(train_set.masks[i]) for i in train_set.indices)
    weight_value = math.sqrt((len(train_set) * 256**2 - foreground) / foreground)
    weight = torch.tensor(weight_value, device=device)
    print("pos_weight", round(weight_value, 4), flush=True)

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False, num_workers=0)
    all_loader = DataLoader(all_set, batch_size=8, shuffle=True, num_workers=0)

    model = ResNet18UNet(pretrained_path=str(PRETRAINED), freeze_encoder=True).to(device)
    OUT.mkdir(parents=True, exist_ok=False)
    history = []
    best_iou = -1.0
    best_stage = None

    # Stage 1: frozen encoder, 8 epochs on 4500.
    optimizer = torch.optim.Adam(decoder_parameters(model), lr=1e-3)
    for epoch in range(1, 9):
        start = time.perf_counter()
        loss = train_epoch(model, train_loader, device, optimizer, weight)
        val_loss, iou = validate(model, val_loader, device, weight)
        row = {"stage": "frozen", "epoch": epoch, "train_loss": loss,
               "val_loss": val_loss, "val_iou": iou,
               "seconds": time.perf_counter() - start}
        history.append(row)
        print(row, flush=True)
        if iou > best_iou:
            best_iou, best_stage = iou, "frozen"
            save_cpu(model, OUT / "stage1.pth")
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)

    print("stage1 best", best_iou, flush=True)

    # Stage 2: unfreeze encoder, 5 epochs, lower lr for the encoder.
    for parameter in model.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.Adam(
        [
            {"params": encoder_parameters(model), "lr": 1e-4},
            {"params": decoder_parameters(model), "lr": 1e-3},
        ]
    )
    for epoch in range(1, 6):
        start = time.perf_counter()
        loss = train_epoch(model, train_loader, device, optimizer, weight)
        val_loss, iou = validate(model, val_loader, device, weight)
        row = {"stage": "finetune", "epoch": epoch, "train_loss": loss,
               "val_loss": val_loss, "val_iou": iou,
               "seconds": time.perf_counter() - start}
        history.append(row)
        print(row, flush=True)
        if iou > best_iou:
            best_iou, best_stage = iou, "finetune"
            save_cpu(model, OUT / "stage2.pth")
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)

    print("stage2 best", best_iou, "selected", best_stage, flush=True)

    # Stage 3: retrain the selected recipe on all 5000.
    checkpoint = torch.load(
        OUT / ("stage2.pth" if best_stage == "finetune" else "stage1.pth"),
        map_location="cpu", weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    if best_stage == "finetune":
        for parameter in model.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.Adam(
            [
                {"params": encoder_parameters(model), "lr": 1e-4},
                {"params": decoder_parameters(model), "lr": 1e-3},
            ]
        )
    else:
        for parameter in encoder_parameters(model):
            parameter.requires_grad = False
        optimizer = torch.optim.Adam(decoder_parameters(model), lr=1e-3)

    for epoch in range(1, 9):
        start = time.perf_counter()
        loss = train_epoch(model, all_loader, device, optimizer, weight)
        row = {"stage": "all5000", "epoch": epoch, "train_loss": loss,
               "seconds": time.perf_counter() - start}
        history.append(row)
        print(row, flush=True)
        save_cpu(model, OUT / "final.pth")
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)

    (OUT / "summary.json").write_text(
        json.dumps({"best_val_iou_256": best_iou, "selected_stage": best_stage}, indent=2),
        encoding="utf-8",
    )
    print("done", best_iou, best_stage, flush=True)


if __name__ == "__main__":
    main()
