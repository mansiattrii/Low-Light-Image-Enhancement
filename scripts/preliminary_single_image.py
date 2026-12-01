"""Preliminary check of the noise-aware denoiser on one image (CPU, about 4 minutes).

Trains the gain-conditioned denoiser and the no-gain ablation for 600 steps on random crops
of ``assets/sample_low.png`` only (Neighbor2Neighbor needs no clean image, so one noisy image
is enough to train on), on top of the frozen default Zero-DCE. Prints the estimated output
noise and saves a zoomed comparison with the bilateral filter.

This is a sanity check, not a result: the real experiments train on all of LOL
(``python -m src.train_denoiser``, see RESEARCH.md).

Usage:
    python scripts/preliminary_single_image.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classical import bilateral_denoise  # noqa: E402
from src.data import read_image, to_tensor, to_uint8  # noqa: E402
from src.metrics import noise_sigma  # noqa: E402
from src.noise_aware import GainDenoiser, NoiseAwareZeroDCE, neighbor2neighbor_loss  # noqa: E402
from src.zerodce import load_model  # noqa: E402

STEPS, CROP, BATCH = 600, 128, 8


def train_on_image(enhancer: torch.nn.Module, x: torch.Tensor, use_gain: bool) -> np.ndarray:
    torch.manual_seed(0)
    denoiser = GainDenoiser(48, 6, use_gain)
    model = NoiseAwareZeroDCE(enhancer, denoiser)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=3e-4)
    for step in range(1, STEPS + 1):
        tops = torch.randint(0, x.shape[2] - CROP, (BATCH,))
        lefts = torch.randint(0, x.shape[3] - CROP, (BATCH,))
        batch = torch.cat(
            [x[..., t : t + CROP, s : s + CROP] for t, s in zip(tops, lefts, strict=True)]
        )
        with torch.no_grad():
            enhanced, gain = model.enhance_and_gain(batch)
        gamma = 2.0 * step / STEPS
        loss, _ = neighbor2neighbor_loss(denoiser, enhanced, gain if use_gain else None, gamma)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model(x)[0][0].permute(1, 2, 0).numpy()


def noisiest_crop(image: np.ndarray, size: int = 140) -> tuple[int, int]:
    gray = cv2.cvtColor(to_uint8(image), cv2.COLOR_RGB2GRAY).astype(float)
    best = (-1.0, 0, 0)
    for y in range(0, gray.shape[0] - size, 20):
        for x in range(0, gray.shape[1] - size, 20):
            window = gray[y : y + size, x : x + size]
            score = float(np.std(window - cv2.GaussianBlur(window, (5, 5), 0)))
            best = max(best, (score, y, x))
    return best[1], best[2]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "results" / "noise_aware" / "preliminary_single_image_crop.png"
    torch.set_num_threads(4)
    x = to_tensor(read_image(root / "assets" / "sample_low.png")).unsqueeze(0)
    enhancer = load_model(root / "weights" / "zerodce.pth").requires_grad_(False)
    with torch.no_grad():
        plain = enhancer(x)[0][0].permute(1, 2, 0).clamp(0, 1).numpy()
    outputs = {
        "zerodce": plain,
        "bilateral": bilateral_denoise(plain, 1.0, 2),
        "nogain": train_on_image(enhancer, x, use_gain=False),
        "gain": train_on_image(enhancer, x, use_gain=True),
    }
    for name, image in outputs.items():
        print(f"{name:<10} noise sigma {noise_sigma(image):5.2f}  brightness {image.mean():.3f}")

    y, x0 = noisiest_crop(plain)
    tiles = []
    for name, image in outputs.items():
        crop = cv2.cvtColor(to_uint8(image[y : y + 140, x0 : x0 + 140]), cv2.COLOR_RGB2BGR)
        tile = cv2.resize(crop, (420, 420), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(tile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
