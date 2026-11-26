"""Tier-0 inference tricks on the validation split.

Variants: threshold sweep, horizontal-flip TTA, hole filling and removal of
tiny connected components. Everything runs on the 500 fixed validation images
at original resolution, so the numbers are comparable to the 14.05% baseline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

CAND = Path(
    r"C:\Users\liao\Desktop\Machine Learning (1105)\group5_repo"
    r"\experiments\phase6\submission_candidate"
)
sys.path.insert(0, str(CAND))
from project import SmallUNet, decode_rle, image_tensor  # noqa: E402

DATA = Path(r"D:\AIGC_Dataset")
THRESHOLDS = [0.3, 0.35, 0.4, 0.45, 0.5]


def postprocess(mask: np.ndarray, min_area: int) -> np.ndarray:
    filled = ndimage.binary_fill_holes(mask)
    if min_area <= 0:
        return filled
    labeled, count = ndimage.label(filled)
    if count == 0:
        return filled
    sizes = ndimage.sum(filled, labeled, range(1, count + 1))
    keep = np.zeros(count + 1, dtype=bool)
    keep[1:] = sizes >= min_area
    return keep[labeled]


def main() -> None:
    frame = pd.read_csv(
        DATA / "train.csv", dtype={"ID": str, "annotation": str}, keep_default_na=False
    ).set_index("ID")
    split = json.loads((CAND / "split.json").read_text(encoding="utf-8"))

    state = torch.load(CAND / "reproduction" / "model.pth", map_location="cpu", weights_only=True)
    model = SmallUNet()
    model.load_state_dict(state["model_state"])
    model.eval()
    size = int(state["image_size"])

    keys = []
    for threshold in THRESHOLDS:
        keys += [
            (threshold, "base"),
            (threshold, "tta"),
            (threshold, "tta+fill"),
            (threshold, "tta+fill+rm50"),
        ]
    counts = {key: [0, 0, 0, 0] for key in keys}  # tp, fp, fn, pixels

    with torch.no_grad():
        for n, identifier in enumerate(split["validation"], 1):
            row = frame.loc[identifier]
            with Image.open(DATA / "train_images" / f"{identifier}.webp") as image:
                rgb = image.convert("RGB")
            height, width = rgb.height, rgb.width
            truth = decode_rle(row["annotation"], height, width).astype(bool)

            logits = model(image_tensor(rgb, size).unsqueeze(0))
            probability = torch.sigmoid(logits[0, 0])
            probability = F.interpolate(
                probability[None, None], size=(height, width), mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()

            flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            logits_flip = model(image_tensor(flipped, size).unsqueeze(0))
            probability_flip = torch.sigmoid(logits_flip[0, 0]).flip(-1)
            probability_flip = F.interpolate(
                probability_flip[None, None], size=(height, width), mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            tta = 0.5 * (probability + probability_flip)

            for threshold in THRESHOLDS:
                base = probability >= threshold
                fused = tta >= threshold
                filled = postprocess(fused, 0)
                cleaned = postprocess(fused, 50)
                for name, mask in (
                    ("base", base),
                    ("tta", fused),
                    ("tta+fill", filled),
                    ("tta+fill+rm50", cleaned),
                ):
                    tp = int((mask & truth).sum())
                    fp = int((mask & ~truth).sum())
                    fn = int((~mask & truth).sum())
                    bucket = counts[(threshold, name)]
                    bucket[0] += tp
                    bucket[1] += fp
                    bucket[2] += fn
                    bucket[3] += truth.size
            if n % 100 == 0:
                print(n, flush=True)

    print(f"{'thr':>5} {'variant':<15} {'IoU':>7} {'P':>7} {'R':>7} {'pred_fg':>8}")
    for threshold, name in keys:
        tp, fp, fn, total = counts[(threshold, name)]
        iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        print(
            f"{threshold:>5} {name:<15} {iou:7.4f} {precision:7.4f} "
            f"{recall:7.4f} {(tp + fp) / total:8.4f}"
        )


if __name__ == "__main__":
    main()
