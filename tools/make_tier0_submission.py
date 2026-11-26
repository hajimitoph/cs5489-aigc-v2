"""Generate the submission with Tier-0 tricks: threshold 0.35 + flip TTA + fill."""

from __future__ import annotations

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
from project import SmallUNet, image_tensor  # noqa: E402

DATA = Path(r"D:\AIGC_Dataset")
THRESHOLD = 0.35


def mask_to_rle(mask: np.ndarray) -> str:
    pixels = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(value) for pair in zip(starts, lengths) for value in pair)


def main() -> None:
    state = torch.load(CAND / "reproduction" / "model.pth", map_location="cpu", weights_only=True)
    model = SmallUNet()
    model.load_state_dict(state["model_state"])
    model.eval()
    size = int(state["image_size"])

    test_dir = DATA / "test_images"
    images = sorted(p for p in test_dir.iterdir() if p.suffix.lower() == ".webp")
    rows = []
    with torch.no_grad():
        for index, path in enumerate(images, 1):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            height, width = rgb.height, rgb.width

            def probability(image_pil):
                logits = model(image_tensor(image_pil, size).unsqueeze(0))
                prob = torch.sigmoid(logits[0, 0])
                return F.interpolate(
                    prob[None, None], size=(height, width), mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()

            base = probability(rgb)
            flipped = probability(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
            fused = 0.5 * (base + flipped[:, ::-1])
            mask = ndimage.binary_fill_holes(fused >= THRESHOLD)
            rows.append({"ID": path.stem, "Predicted": mask_to_rle(mask)})
            if index % 100 == 0:
                print(index, flush=True)

    submission = pd.DataFrame(rows, columns=["ID", "Predicted"])
    out = CAND / "reproduction" / "submission_tier0.csv"
    submission.to_csv(out, index=False)
    print("saved", out, len(submission), "rows")


if __name__ == "__main__":
    main()
