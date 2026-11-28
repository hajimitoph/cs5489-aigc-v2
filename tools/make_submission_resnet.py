"""Generate a submission from a ResNet18-UNet checkpoint on CPU."""

from __future__ import annotations

import argparse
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
from resnet_unet import ResNet18UNet  # noqa: E402


def mask_to_rle(mask: np.ndarray) -> str:
    pixels = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(value) for pair in zip(starts, lengths) for value in pair)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, default=Path(r"D:\AIGC_Dataset\test_images"))
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--fill", action="store_true")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ResNet18UNet(pretrained_path=None, freeze_encoder=False)
    model.load_state_dict(state["model_state"])
    model.eval()

    images = sorted(p for p in args.test_dir.iterdir() if p.suffix.lower() == ".webp")
    rows = []
    with torch.no_grad():
        for index, path in enumerate(images, 1):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            height, width = rgb.height, rgb.width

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
            mask = fused >= args.threshold
            if args.fill:
                mask = ndimage.binary_fill_holes(mask)
            rows.append({"ID": path.stem, "Predicted": mask_to_rle(mask)})
            if index % 100 == 0:
                print(index, flush=True)

    submission = pd.DataFrame(rows, columns=["ID", "Predicted"])
    submission.to_csv(args.out, index=False)
    print("saved", args.out, len(submission), "rows")


if __name__ == "__main__":
    main()
