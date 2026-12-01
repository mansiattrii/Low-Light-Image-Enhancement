"""Published zero-reference enhancers used as baselines, re-implemented for inference only.

- SCI: Ma et al., "Toward Fast, Flexible, and Robust Low-Light Image Enhancement", CVPR 2022.
  Inference network of https://github.com/vis-opt-group/SCI (CVPR/model.py, ``Finetunemodel``),
  MIT licence: one illumination-estimation module; the output is input / illumination.
- RUAS: Liu et al., "Retinex-inspired Unrolling with Cooperative Prior Architecture Search for
  Low-light Image Enhancement", CVPR 2021. Network of https://github.com/KarelZhang/RUAS
  (model.py, operations.py, genotypes.py): three unrolled illumination-estimation modules (IEM)
  followed by a noise-removal module (NRM), with the searched genotypes. The repository has no
  licence file, so neither its code nor its weights are redistributed here.

The official checkpoints are plain state dicts; ``scripts/fetch_baselines.py`` downloads them
into ``data/baselines/``. Layer names match the checkpoints, so they load with strict checking.
Equivalence with the official code was checked once (docs/run_log.md).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor


class SCI(nn.Module):
    """SCI's illumination-estimation network (``EnhanceNetwork(layers=1, channels=3)``)."""

    def __init__(self, layers: int = 1, channels: int = 3) -> None:
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.ReLU())
        # The official code appends the same module ``layers`` times, so ``conv`` and
        # ``blocks.i`` share weights and both appear in the state dict.
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU()
        )
        self.blocks = nn.ModuleList([self.conv for _ in range(layers)])
        self.out_conv = nn.Sequential(nn.Conv2d(channels, 3, 3, padding=1), nn.Sigmoid())

    def illumination(self, x: Tensor) -> Tensor:
        fea = self.in_conv(x)
        for block in self.blocks:
            fea = fea + block(fea)
        return torch.clamp(self.out_conv(fea) + x, 0.0001, 1.0)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        illumination = self.illumination(x)
        return torch.clamp(x / illumination, 0.0, 1.0), illumination


def _conv(c_in: int, c_out: int, kernel: int, dilation: int = 1) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, kernel, padding=(kernel - 1) // 2 * dilation, dilation=dilation)


class _Op(nn.Module):
    """RUAS search-space operation: identity, convolution, or convolution plus input."""

    def __init__(self, name: str, channels: int) -> None:
        super().__init__()
        self.residual = name.startswith("res")
        self.op: nn.Module | None = None
        if name != "skip_connect":
            kernel = 1 if name.endswith("1x1") else 3
            dilation = 2 if "dilconv" in name else 1
            self.op = _conv(channels, channels, kernel, dilation)

    def forward(self, x: Tensor) -> Tensor:
        if self.op is None:
            return x
        return self.op(x) + x if self.residual else self.op(x)


# Searched genotypes (genotypes.py): operations for c1_d, c1_r, c2_d, c2_r, c3_d, c3_r, c4.
IEM_GENOTYPE = (
    "skip_connect",
    "resconv_1x1",
    "resdilconv_3x3",
    "conv_3x3",
    "conv_3x3",
    "skip_connect",
    "conv_3x3",
)
NRM_GENOTYPE = (
    "resconv_1x1",
    "resconv_1x1",
    "resdilconv_3x3",
    "skip_connect",
    "resconv_1x1",
    "resconv_1x1",
    "skip_connect",
)


class _SearchBlock(nn.Module):
    def __init__(self, channels: int, genotype: tuple[str, ...]) -> None:
        super().__init__()
        names = ("c1_d", "c1_r", "c2_d", "c2_r", "c3_d", "c3_r", "c4")
        for name, op in zip(names, genotype, strict=True):
            setattr(self, name, _Op(op, channels))
        self.act = nn.LeakyReLU(0.05)
        self.c5 = _conv(channels * 4, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        d1 = self.act(self.c1_d(x))
        r1 = self.act(self.c1_r(x) + x)
        d2 = self.act(self.c2_d(r1))
        r2 = self.act(self.c2_r(r1) + r1)
        d3 = self.act(self.c3_d(r2))
        r3 = self.act(self.c3_r(r2) + r2)
        r4 = self.act(self.c4(r3))
        return self.c5(torch.cat([d1, d2, d3, r4], dim=1))


def _local_max(x: Tensor) -> Tensor:
    """Maximum over each 2x2 neighbourhood (the official ``max_operation``)."""
    x = nn.functional.pad(x, (1, 1, 1, 1))[:, :, 1:, 1:]
    x = torch.max(x[:, :, :-1, :], x[:, :, 1:, :])
    return torch.max(x[:, :, :, :-1], x[:, :, :, 1:])


class _IEM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cell = _SearchBlock(3, IEM_GENOTYPE)

    def forward(self, y: Tensor, u: Tensor, k: int) -> Tensor:
        t_hat = _local_max(y) if k == 0 else _local_max(u) - 0.5 * (u - y)
        t = torch.clamp(torch.sigmoid(self.cell(t_hat)), 0.001, 1.0)
        return torch.clamp(y / t, 0.0, 1.0)


class _EnhanceNet(nn.Module):
    def __init__(self, stages: int) -> None:
        super().__init__()
        self.iems = nn.ModuleList([_IEM() for _ in range(stages)])

    def forward(self, y: Tensor) -> Tensor:
        u = torch.ones_like(y)
        for k, iem in enumerate(self.iems):
            u = iem(y, u, k)
        return u


class _DenoiseNet(nn.Module):
    def __init__(self, layers: int, channels: int) -> None:
        super().__init__()
        self.stem = _conv(3, channels, 3)
        self.nrms = nn.ModuleList([_SearchBlock(channels, NRM_GENOTYPE) for _ in range(layers)])
        self.activate = nn.Sequential(_conv(channels, 3, 3))

    def forward(self, x: Tensor) -> Tensor:
        feat = self.stem(x)
        for nrm in self.nrms:
            feat = nrm(feat)
        return x - self.activate(feat)


class RUAS(nn.Module):
    """RUAS with its LOL configuration: 3 IEMs, then the NRM denoiser (``u_list[-1]``)."""

    def __init__(self) -> None:
        super().__init__()
        self.enhance_net = _EnhanceNet(stages=3)
        self.denoise_net = _DenoiseNet(layers=3, channels=6)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        enhanced = self.enhance_net(x)
        return self.denoise_net(enhanced), enhanced


BASELINES = {"sci": SCI, "ruas": RUAS}


def load_baseline(name: str, path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Build baseline ``name`` and load an official checkpoint (strict key check)."""
    if name not in BASELINES:
        raise ValueError(f"Unknown baseline {name!r}; expected one of {sorted(BASELINES)}")
    state = torch.load(path, map_location=device, weights_only=True)
    if name == "sci":
        # The checkpoint holds SCI's training network; inference uses only "enhance.*".
        state = {
            k.removeprefix("enhance."): v for k, v in state.items() if k.startswith("enhance.")
        }
    model = BASELINES[name]()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
