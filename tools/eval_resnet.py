"""Evaluate a ResNet18-UNet checkpoint on the validation split at original resolution."""

from __future__ import annotations

import argparse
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
sys.path.insert(0, r"C:\Users\liao\Desktop\Machine Learning (1105)")
from project import decode_rle  # noqa: E402
from resnet_unet import ResNet18UNet  # noqa: E402

DATA = Path(r"D:\AIGC_Dataset")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.35])
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--fill", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(
        DATA / "train.csv", dtype={"ID": str, "annotation": str}, keep_default_na=False
    ).set_index("ID")
    split = json.loads((CAND / "split.json").read_text(encoding="utf-8"))

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ResNet18UNet(pretrained_path=None, freeze_encoder=False)
    model.load_state_dict(state["model_state"])
    model.eval()

    counts = {t: [0, 0, 0, 0] for t in args.thresholds}
    with torch.no_grad():
        for n, identifier in enumerate(split["validation"], 1):
            row = frame.loc[identifier]
            with Image.open(DATA / "train_images" / f"{identifier}.webp") as image:
                rgb = image.convert("RGB")
            height, width = rgb.height, rgb.width
            truth = decode_rle(row["annotation"], height, width).astype(bool)

            def probability(image_pil):
                tensor = torch.from_numpy(
                    np.asarray(image_pil.resize((256, 256), Image.Resampling.BILINEAR))
                ).permute(2, 0, 1).float().div_(255.0)[None]
                logits = model(tensor)
                prob = torch.sigmoid(logits[0, 0])
                return F.interpolate(
                    prob[None, None], size=(height, width), mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()

            fused = probability(rgb)
            if args.tta:
                flipped = probability(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                fused = 0.5 * (fused + flipped[:, ::-1])

            for threshold in args.thresholds:
                mask = fused >= threshold
                if args.fill:
                    mask = ndimage.binary_fill_holes(mask)
                tp = int((mask & truth).sum())
                fp = int((mask & ~truth).sum())
                fn = int((~mask & truth).sum())
                bucket = counts[threshold]
                bucket[0] += tp
                bucket[1] += fp
                bucket[2] += fn
                bucket[3] += truth.size
            if n % 100 == 0:
                print(n, flush=True)

    print(f"{'thr':>5} {'IoU':>7} {'P':>7} {'R':>7} {'pred_fg':>8}")
    for threshold in args.thresholds:
        tp, fp, fn, total = counts[threshold]
        print(
            f"{threshold:>5} {tp / (tp + fp + fn):7.4f} "
            f"{tp / (tp + fp):7.4f} {tp / (tp + fn):7.4f} {(tp + fp) / total:8.4f}"
        )


if __name__ == "__main__":
    main()
