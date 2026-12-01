"""Zero-DCE and Zero-DCE++: curve-estimation networks and the iterative light-enhancement curve.

Zero-DCE: Guo et al., CVPR 2020. Zero-DCE++: Li, Guo and Loy, TPAMI 2021 (depthwise separable
convolutions, one curve map shared by all iterations, curves estimated on a downscaled input).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def le_curve(x: Tensor, alpha: Tensor) -> Tensor:
    """One light-enhancement step, ``LE(x) = x + alpha * x * (1 - x)`` (paper Eq. 1).

    For x in [0, 1] and alpha in [-1, 1] the output stays in [0, 1], is monotonic in x,
    and keeps 0 and 1 fixed.
    """
    return x + alpha * x * (1.0 - x)


def iteration_alphas(alphas: Tensor, iterations: int | None = None) -> list[Tensor]:
    """The 3-channel alpha map used at each iteration.

    ``alphas`` is either (B, 3 * n, H, W), one map per iteration (Zero-DCE), or (B, 3, H, W)
    shared by all ``iterations`` (Zero-DCE++).
    """
    maps = list(torch.split(alphas, 3, dim=1))
    if len(maps) == 1 and iterations:
        return maps * iterations
    return maps


def apply_curves(x: Tensor, alphas: Tensor, iterations: int | None = None) -> Tensor:
    """Apply the curve iteratively, one 3-channel alpha map per iteration (paper Eq. 2-3).

    ``alphas`` has shape (B, 3 * n, H, W); iteration k uses channels [3k, 3k + 3). A single
    3-channel map is reused ``iterations`` times (Zero-DCE++).
    """
    for alpha in iteration_alphas(alphas, iterations):
        x = le_curve(x, alpha)
    return x


def curve_gain(x: Tensor, alphas: Tensor, iterations: int | None = None) -> Tensor:
    """Per-pixel slope d(output)/d(input) of the iterated curve, same shape as ``x``.

    By the chain rule the slope is the product of the slopes of each step,
    ``dLE/dx = 1 + alpha * (1 - 2x)``, evaluated at that step's input. Noise in the input is
    multiplied by this factor (to first order), so it is a map of noise amplification.
    """
    gain = torch.ones_like(x)
    for alpha in iteration_alphas(alphas, iterations):
        gain = gain * (1.0 + alpha * (1.0 - 2.0 * x))
        x = le_curve(x, alpha)
    return gain


class DCENet(nn.Module):
    """Seven 3x3 conv layers with symmetric concatenation; predicts per-pixel curve maps.

    No pooling or batch normalization, so it runs on any input size and every alpha
    value depends only on a local neighbourhood of the input.
    """

    def __init__(self, features: int = 32, iterations: int = 8) -> None:
        super().__init__()
        self.iterations = iterations

        def conv(in_ch: int, out_ch: int) -> nn.Conv2d:
            return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)

        self.conv1 = conv(3, features)
        self.conv2 = conv(features, features)
        self.conv3 = conv(features, features)
        self.conv4 = conv(features, features)
        self.conv5 = conv(2 * features, features)
        self.conv6 = conv(2 * features, features)
        self.conv7 = conv(2 * features, 3 * iterations)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return the enhanced image and the alpha maps, shaped (B, 3, H, W) and (B, 3n, H, W)."""
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        x3 = F.relu(self.conv3(x2))
        x4 = F.relu(self.conv4(x3))
        x5 = F.relu(self.conv5(torch.cat([x3, x4], dim=1)))
        x6 = F.relu(self.conv6(torch.cat([x2, x5], dim=1)))
        alphas = torch.tanh(self.conv7(torch.cat([x1, x6], dim=1)))
        return apply_curves(x, alphas), alphas


class SeparableConv(nn.Module):
    """3x3 depthwise convolution followed by a 1x1 pointwise convolution."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise(self.depthwise(x))


class DCENetPP(nn.Module):
    """Zero-DCE++: DCE-Net's topology with depthwise separable convolutions.

    Predicts one 3-channel curve map that is reused for every iteration, on an input
    downscaled by ``scale_factor``; the map is upsampled bilinearly to full resolution. The
    curves are smooth, so estimating them at low resolution loses little and makes
    inference cost almost independent of image size. 10,561 parameters with 32 features.
    """

    def __init__(self, features: int = 32, iterations: int = 8, scale_factor: int = 1) -> None:
        super().__init__()
        self.iterations = iterations
        self.scale_factor = scale_factor
        self.conv1 = SeparableConv(3, features)
        self.conv2 = SeparableConv(features, features)
        self.conv3 = SeparableConv(features, features)
        self.conv4 = SeparableConv(features, features)
        self.conv5 = SeparableConv(2 * features, features)
        self.conv6 = SeparableConv(2 * features, features)
        self.conv7 = SeparableConv(2 * features, 3)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return the enhanced image (B, 3, H, W) and the shared alpha map (B, 3, H, W)."""
        size = x.shape[-2:]
        small = x
        if self.scale_factor > 1:
            low_size = (max(1, size[0] // self.scale_factor), max(1, size[1] // self.scale_factor))
            small = F.interpolate(x, size=low_size, mode="bilinear", align_corners=False)
        x1 = F.relu(self.conv1(small))
        x2 = F.relu(self.conv2(x1))
        x3 = F.relu(self.conv3(x2))
        x4 = F.relu(self.conv4(x3))
        x5 = F.relu(self.conv5(torch.cat([x3, x4], dim=1)))
        x6 = F.relu(self.conv6(torch.cat([x2, x5], dim=1)))
        alphas = torch.tanh(self.conv7(torch.cat([x1, x6], dim=1)))
        if alphas.shape[-2:] != size:
            alphas = F.interpolate(alphas, size=size, mode="bilinear", align_corners=False)
        return apply_curves(x, alphas, self.iterations), alphas


ARCHITECTURES = ("dce", "dce++")


def build_model(
    arch: str = "dce", features: int = 32, iterations: int = 8, scale_factor: int = 1
) -> nn.Module:
    """Create Zero-DCE (``dce``) or Zero-DCE++ (``dce++``)."""
    if arch == "dce":
        return DCENet(features, iterations)
    if arch == "dce++":
        return DCENetPP(features, iterations, scale_factor)
    raise ValueError(f"Unknown architecture {arch!r}; choose from {ARCHITECTURES}")


def model_from_config(zcfg: dict, scale_factor: int | None = None) -> nn.Module:
    """Create the curve network described by the ``zerodce`` config section."""
    return build_model(
        zcfg.get("arch", "dce"),
        zcfg["features"],
        zcfg["iterations"],
        zcfg.get("scale_factor", 1) if scale_factor is None else scale_factor,
    )


def init_weights(model: nn.Module) -> None:
    """Initialize conv weights from N(0, 0.02) and biases to zero, as in the paper."""
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    features: int = 32,
    iterations: int = 8,
    arch: str = "dce",
    scale_factor: int = 1,
) -> nn.Module:
    """Load curve-network weights from a plain state dict or a training checkpoint.

    ``scale_factor`` (Zero-DCE++ only) is an inference setting, not stored in the weights.
    """
    state = torch.load(path, map_location=device, weights_only=True)
    if "model" in state:
        state = state["model"]
    model = build_model(arch, features, iterations, scale_factor)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def enhance_array(
    model: nn.Module, image: np.ndarray, device: str | torch.device = "cpu"
) -> np.ndarray:
    """Enhance one float32 RGB image in [0, 1] with shape (H, W, 3); returns the same layout."""
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0).to(device)
    enhanced, _ = model(x)
    return enhanced.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
