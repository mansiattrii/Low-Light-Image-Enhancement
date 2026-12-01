from pathlib import Path

import numpy as np
import pytest
import torch

from src.noise_aware import (
    GainDenoiser,
    NoiseAwareZeroDCE,
    load_denoiser,
    load_variant,
    neighbor2neighbor_loss,
    neighbour_subsample,
    sample_neighbour_pairs,
    save_denoiser,
    variant_files,
)
from src.zerodce import (
    DCENet,
    DCENetPP,
    apply_curves,
    build_model,
    count_parameters,
    curve_gain,
    enhance_array,
    init_weights,
)

ZERO_DCE_PP_PARAMETER_COUNT = 10_561  # official Zero-DCE++ with 32 features


@pytest.mark.parametrize("channels", [24, 3])
def test_curve_gain_matches_autograd(channels: int) -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 3, 9, 11, requires_grad=True)
    alphas = torch.rand(2, channels, 9, 11) * 2 - 1
    (grad,) = torch.autograd.grad(apply_curves(x, alphas, 8).sum(), x)
    assert torch.allclose(curve_gain(x.detach(), alphas, 8), grad, atol=1e-5)


def test_curve_gain_is_large_for_dark_pixels() -> None:
    x = torch.tensor([0.0, 0.5, 1.0]).view(1, 1, 1, 3).expand(1, 3, 1, 3)
    gain = curve_gain(x, torch.ones(1, 24, 1, 3))
    assert gain[0, 0, 0, 0] == pytest.approx(256.0)  # (1 + 1)^8 at black
    assert gain[0, 0, 0, 2] == pytest.approx(0.0)  # slope 0 at white


def test_shared_alpha_equals_repeated_maps() -> None:
    x, alpha = torch.rand(1, 3, 6, 6), torch.rand(1, 3, 6, 6) * 2 - 1
    assert torch.allclose(apply_curves(x, alpha, 8), apply_curves(x, alpha.repeat(1, 8, 1, 1)))


def test_zero_dce_pp_parameter_count() -> None:
    assert count_parameters(DCENetPP()) == ZERO_DCE_PP_PARAMETER_COUNT


@pytest.mark.parametrize("scale", [1, 4])
@pytest.mark.parametrize("size", [(64, 64), (37, 53), (1, 1)])
def test_zero_dce_pp_shapes(scale: int, size: tuple[int, int]) -> None:
    model = build_model("dce++", scale_factor=scale)
    init_weights(model)
    with torch.no_grad():
        enhanced, alphas = model(torch.rand(2, 3, *size))
    assert enhanced.shape == (2, 3, *size)
    assert alphas.shape == (2, 3, *size)
    assert enhanced.min() >= 0 and enhanced.max() <= 1


def test_build_model_rejects_unknown_arch() -> None:
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("unet")


def test_neighbour_subsample_takes_adjacent_pixels() -> None:
    h, w = 6, 8
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    coords = torch.stack([ys, xs, ys * 0]).float().unsqueeze(0).repeat(2, 1, 1, 1)
    pairs = sample_neighbour_pairs(2, h, w, torch.Generator().manual_seed(0))
    a, b = neighbour_subsample(coords, pairs)
    assert a.shape == b.shape == (2, 3, h // 2, w // 2)
    distance = (a[:, 0] - b[:, 0]).abs() + (a[:, 1] - b[:, 1]).abs()
    assert torch.all(distance == 1)
    # Both pixels come from the same 2x2 cell.
    cell_y, cell_x = torch.meshgrid(torch.arange(h // 2), torch.arange(w // 2), indexing="ij")
    for t in (a, b):
        assert torch.all(t[:, 0] // 2 == cell_y) and torch.all(t[:, 1] // 2 == cell_x)


def test_denoiser_starts_as_identity_and_needs_gain() -> None:
    image, gain = torch.rand(1, 3, 20, 24), torch.rand(1, 3, 20, 24) * 10
    denoiser = GainDenoiser(features=16, depth=4)
    assert torch.equal(denoiser(image, gain), image)
    with pytest.raises(ValueError, match="gain"):
        denoiser(image)
    assert torch.equal(GainDenoiser(features=16, depth=4, use_gain=False)(image), image)


def test_neighbor2neighbor_training_removes_noise() -> None:
    torch.manual_seed(0)
    clean = torch.linspace(0.2, 0.8, 32).view(1, 1, 1, 32).expand(4, 3, 32, 32)
    denoiser = GainDenoiser(features=16, depth=4, use_gain=False)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=3e-3)
    for _ in range(400):
        noisy = clean + 0.1 * torch.randn_like(clean)
        loss, terms = neighbor2neighbor_loss(denoiser, noisy, None, gamma=1.0)
        assert np.isfinite(loss.item()) and set(terms) == {"reconstruction", "regularization"}
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    noisy = clean + 0.1 * torch.randn_like(clean)
    with torch.no_grad():
        error = (denoiser(noisy) - clean).pow(2).mean().sqrt().item()
    assert error < 0.05  # the noisy input is 0.1 away from clean


def test_save_load_and_variant_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    curve = DCENet()
    init_weights(curve)
    torch.save(curve.state_dict(), tmp_path / "curve.pth")
    denoiser = GainDenoiser(features=16, depth=4)
    torch.nn.init.normal_(denoiser.body[-1].weight, std=0.01)
    save_denoiser(tmp_path / "den.pth", denoiser)

    loaded = load_denoiser(tmp_path / "den.pth")
    assert loaded.arch() == denoiser.arch()
    x, g = torch.rand(1, 3, 12, 12), torch.rand(1, 3, 12, 12)
    assert torch.allclose(loaded(x, g), denoiser(x, g))

    variant = {
        "weights": str(tmp_path / "curve.pth"),
        "denoiser": str(tmp_path / "den.pth"),
        "denoiser_strength": 0.5,
    }
    assert variant_files(variant) == [variant["weights"], variant["denoiser"]]
    model = load_variant(variant, {"features": 32, "iterations": 8})
    assert isinstance(model, NoiseAwareZeroDCE) and model.denoiser.strength == 0.5
    out = enhance_array(model, np.random.default_rng(0).random((10, 14, 3), dtype=np.float32))
    assert out.shape == (10, 14, 3) and out.min() >= 0 and out.max() <= 1

    plain = load_variant({"weights": variant["weights"]}, {"features": 32, "iterations": 8})
    assert isinstance(plain, DCENet)
