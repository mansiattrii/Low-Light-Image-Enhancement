"""Noise-aware Zero-DCE: a gain-conditioned denoiser trained without reference images.

Brightening a dark image multiplies its sensor noise by the slope of the curve at each pixel
(``src.zerodce.curve_gain``): up to 2^8 = 256 for the darkest pixels with Zero-DCE's eight
iterations, close to 1 where the image was already bright. A fixed filter after
enhancement treats every pixel the same. Here a small residual CNN removes the noise and is
told, for every pixel, how strongly the curve amplified it.

The denoiser is trained with the Neighbor2Neighbor loss (Huang et al., CVPR 2021): two
half-resolution images are sampled from neighbouring pixels of the same noisy image. They
show the same scene with independent noise, so predicting one from the other learns to
remove noise without ever seeing a clean image. Together with Zero-DCE's zero-reference
losses, the whole pipeline is trained without any normal-light reference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.zerodce import curve_gain, load_model

# ln(256): the largest slope of 8 curve iterations; scales log-gain to roughly [-1, 1].
_LOG_MAX_GAIN = 5.545


def gain_features(gain: Tensor) -> Tensor:
    """Log-scaled noise amplification, about 0 where the curve leaves noise unchanged."""
    return torch.log(gain.clamp_min(1e-3)) / _LOG_MAX_GAIN


class GainDenoiser(nn.Module):
    """Residual CNN that predicts the noise in an enhanced image and subtracts it.

    With ``use_gain`` the curve's per-pixel slope (3 channels) is an extra input, so the
    network can remove more noise where the curve amplified it more. Without it, the network
    must infer the noise level from the image alone (the ablation).
    Dilated convolutions (1, 2, 4, ...) widen the receptive field without pooling, so the
    network runs on any image size.
    """

    def __init__(self, features: int = 48, depth: int = 6, use_gain: bool = True) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError(f"depth must be at least 3, got {depth}")
        self.features, self.depth, self.use_gain = features, depth, use_gain
        self.strength = 1.0  # inference-time scale of the removed noise (1 = as trained)
        in_ch = 6 if use_gain else 3
        dilations = [1] + [2 ** min(i, 2) for i in range(depth - 2)] + [1]
        layers: list[nn.Module] = []
        for i, dilation in enumerate(dilations[:-1]):
            layers += [
                nn.Conv2d(
                    in_ch if i == 0 else features, features, 3, padding=dilation, dilation=dilation
                ),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(features, 3, 3, padding=1))
        self.body = nn.Sequential(*layers)
        nn.init.zeros_(self.body[-1].weight)  # start as the identity: predicts zero noise
        nn.init.zeros_(self.body[-1].bias)

    def arch(self) -> dict[str, Any]:
        return {"features": self.features, "depth": self.depth, "use_gain": self.use_gain}

    def forward(self, image: Tensor, gain: Tensor | None = None) -> Tensor:
        """Denoise ``image`` (B, 3, H, W); ``gain`` (B, 3, H, W) is required with use_gain."""
        inputs = image
        if self.use_gain:
            if gain is None:
                raise ValueError("This denoiser is conditioned on the curve gain; pass gain")
            inputs = torch.cat([image, gain_features(gain)], dim=1)
        return image - self.strength * self.body(inputs)


class NoiseAwareZeroDCE(nn.Module):
    """Curve network followed by the gain-conditioned denoiser.

    ``forward`` returns (output, alphas) like the curve networks, so every function that
    accepts a Zero-DCE model (``enhance_array``, evaluation, the API) accepts this too.
    """

    def __init__(self, enhancer: nn.Module, denoiser: GainDenoiser) -> None:
        super().__init__()
        self.enhancer, self.denoiser = enhancer, denoiser

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        enhanced, alphas = self.enhancer(x)
        gain = curve_gain(x, alphas, self.enhancer.iterations)
        return self.denoiser(enhanced, gain).clamp(0.0, 1.0), alphas

    def enhance_and_gain(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """The curve network's output and its per-pixel slope, without denoising."""
        enhanced, alphas = self.enhancer(x)
        return enhanced, curve_gain(x, alphas, self.enhancer.iterations)


# Neighbour pairs inside a 2x2 cell, indexed 0 = top-left, 1 = top-right, 2 = bottom-left,
# 3 = bottom-right (the channel order of F.pixel_unshuffle). Both orders of each of the four
# adjacent pairs, as in Neighbor2Neighbor.
_NEIGHBOUR_PAIRS = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3], [1, 0], [2, 0], [3, 1], [3, 2]])


def sample_neighbour_pairs(
    batch: int, height: int, width: int, generator: torch.Generator | None = None
) -> Tensor:
    """Random neighbour pair for every 2x2 cell: shape (B, 1, H // 2, W // 2, 2)."""
    choice = torch.randint(0, 8, (batch, 1, height // 2, width // 2), generator=generator)
    return _NEIGHBOUR_PAIRS[choice]


def neighbour_subsample(image: Tensor, pairs: Tensor) -> tuple[Tensor, Tensor]:
    """Split ``image`` into two half-resolution images of neighbouring pixels.

    ``pairs`` comes from ``sample_neighbour_pairs``; using the same pairs for several images
    (the noisy image, its gain map, a denoised version) keeps them aligned.
    """
    b, c, h, w = image.shape
    h2, w2 = h // 2, w // 2
    cells = F.pixel_unshuffle(image[..., : 2 * h2, : 2 * w2], 2).view(b, c, 4, h2, w2)
    pairs = pairs.to(image.device)

    def take(k: int) -> Tensor:
        index = pairs[..., k].unsqueeze(2).expand(b, c, 1, h2, w2)
        return torch.gather(cells, 2, index).squeeze(2)

    return take(0), take(1)


def neighbor2neighbor_loss(
    denoiser: GainDenoiser,
    noisy: Tensor,
    gain: Tensor | None,
    gamma: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Neighbor2Neighbor loss (Huang et al., 2021, Eq. 9).

    ``||f(g1(y)) - g2(y)||^2 + gamma * ||f(g1(y)) - g2(y) - (g1(f(y)) - g2(f(y)))||^2``.
    The first term learns to predict one noisy neighbour from the other; the second corrects
    for the two sub-images not showing exactly the same pixels. ``f(y)`` is computed without
    gradients, as in the paper.
    """
    pairs = sample_neighbour_pairs(noisy.shape[0], *noisy.shape[-2:], generator=generator)
    noisy1, noisy2 = neighbour_subsample(noisy, pairs)
    gain1 = neighbour_subsample(gain, pairs)[0] if gain is not None else None
    with torch.no_grad():
        full = denoiser(noisy, gain)
        full1, full2 = neighbour_subsample(full, pairs)
    diff = denoiser(noisy1, gain1) - noisy2
    reconstruction = (diff**2).mean()
    regularization = ((diff - (full1 - full2)) ** 2).mean()
    total = reconstruction + gamma * regularization
    return total, {"reconstruction": reconstruction.item(), "regularization": regularization.item()}


def save_denoiser(path: str | Path, denoiser: GainDenoiser) -> None:
    """Save the weights together with the architecture needed to rebuild the network."""
    torch.save({"model": denoiser.state_dict(), "arch": denoiser.arch()}, path)


def load_denoiser(path: str | Path, device: str | torch.device = "cpu") -> GainDenoiser:
    """Load a denoiser saved by ``save_denoiser`` or a training checkpoint."""
    state = torch.load(path, map_location=device, weights_only=True)
    denoiser = GainDenoiser(**state["arch"])
    denoiser.load_state_dict(state["model"])
    return denoiser.to(device).eval()


def load_variant(
    variant: dict[str, Any], zcfg: dict[str, Any], device: str | torch.device = "cpu"
) -> nn.Module:
    """Load one evaluated model: a curve network, optionally followed by a denoiser.

    ``variant`` keys: ``weights`` (curve network), optional ``arch`` and ``scale_factor``
    (default: the ``zerodce`` config), optional ``denoiser`` (weights path) and
    ``denoiser_strength``.
    """
    if variant.get("baseline"):
        from src.baselines import load_baseline

        return load_baseline(variant["baseline"], variant["weights"], device)
    enhancer = load_model(
        variant["weights"],
        device,
        zcfg["features"],
        zcfg["iterations"],
        variant.get("arch", zcfg.get("arch", "dce")),
        variant.get("scale_factor", zcfg.get("scale_factor", 1)),
    )
    if not variant.get("denoiser"):
        return enhancer
    denoiser = load_denoiser(variant["denoiser"], device)
    denoiser.strength = float(variant.get("denoiser_strength", 1.0))
    return NoiseAwareZeroDCE(enhancer, denoiser).to(device).eval()


def variant_files(variant: dict[str, Any]) -> list[str]:
    """Weight files a variant needs (for skipping variants that are not trained yet)."""
    return [variant["weights"]] + ([variant["denoiser"]] if variant.get("denoiser") else [])
