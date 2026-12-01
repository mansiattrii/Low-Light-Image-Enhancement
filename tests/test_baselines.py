from pathlib import Path

import numpy as np
import pytest
import torch

from src.baselines import RUAS, SCI, load_baseline
from src.noise_aware import load_variant
from src.zerodce import enhance_array

# Parameter names and shapes of the official checkpoints (SCI CVPR/weights/medium.pt with the
# "enhance." prefix removed; RUAS ckpt/lol.pt). A wrong layer or genotype changes this set.
SCI_SHAPES = {
    "in_conv.0.weight": (3, 3, 3, 3),
    "in_conv.0.bias": (3,),
    "conv.0.weight": (3, 3, 3, 3),
    "conv.0.bias": (3,),
    "conv.1.weight": (3,),
    "conv.1.bias": (3,),
    "conv.1.running_mean": (3,),
    "conv.1.running_var": (3,),
    "conv.1.num_batches_tracked": (),
    "blocks.0.0.weight": (3, 3, 3, 3),
    "blocks.0.0.bias": (3,),
    "blocks.0.1.weight": (3,),
    "blocks.0.1.bias": (3,),
    "blocks.0.1.running_mean": (3,),
    "blocks.0.1.running_var": (3,),
    "blocks.0.1.num_batches_tracked": (),
    "out_conv.0.weight": (3, 3, 3, 3),
    "out_conv.0.bias": (3,),
}


def _ruas_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    for i in range(3):
        p = f"enhance_net.iems.{i}.cell."
        shapes |= {
            p + "c1_r.op.weight": (3, 3, 1, 1),
            p + "c2_d.op.weight": (3, 3, 3, 3),
            p + "c2_r.op.weight": (3, 3, 3, 3),
            p + "c3_d.op.weight": (3, 3, 3, 3),
            p + "c4.op.weight": (3, 3, 3, 3),
            p + "c5.weight": (3, 12, 1, 1),
        }
    shapes["denoise_net.stem.weight"] = (6, 3, 3, 3)
    for i in range(3):
        p = f"denoise_net.nrms.{i}."
        shapes |= {
            p + "c1_d.op.weight": (6, 6, 1, 1),
            p + "c1_r.op.weight": (6, 6, 1, 1),
            p + "c2_d.op.weight": (6, 6, 3, 3),
            p + "c3_d.op.weight": (6, 6, 1, 1),
            p + "c3_r.op.weight": (6, 6, 1, 1),
            p + "c5.weight": (6, 24, 1, 1),
        }
    shapes["denoise_net.activate.0.weight"] = (3, 6, 3, 3)
    for name in [k for k in shapes if k.endswith(".weight")]:
        shapes[name[: -len("weight")] + "bias"] = (shapes[name][0],)
    return shapes


def _shapes(module: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def test_sci_matches_official_checkpoint_layout() -> None:
    assert _shapes(SCI()) == SCI_SHAPES


def test_ruas_matches_official_checkpoint_layout() -> None:
    expected = _ruas_shapes()
    assert len(expected) == 76
    assert _shapes(RUAS()) == expected


@pytest.mark.parametrize("cls", [SCI, RUAS])
def test_baselines_brighten_and_keep_shape(cls: type[torch.nn.Module]) -> None:
    torch.manual_seed(0)
    model = cls().eval()
    x = torch.rand(1, 3, 23, 31) * 0.2
    with torch.no_grad():
        out, _ = model(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    # RUAS returns input minus predicted noise unclamped, as the official code does (it clips
    # when saving; enhance_array clamps). SCI divides by an illumination in (0, 1] and clamps,
    # so it is never darker than the input.
    if cls is SCI:
        assert out.min() >= 0 and out.max() <= 1
        assert torch.all(out >= x - 1e-6)


def test_load_baseline_from_official_style_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(1)
    sci = SCI()
    # Official SCI checkpoints hold the training network: "enhance.*" plus "calibrate.*".
    state = {f"enhance.{k}": v for k, v in sci.state_dict().items()}
    state["calibrate.in_conv.0.weight"] = torch.zeros(16, 3, 3, 3)
    torch.save(state, tmp_path / "sci.pt")
    loaded = load_baseline("sci", tmp_path / "sci.pt")
    for k, v in sci.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
    assert not loaded.training


def test_load_baseline_rejects_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="baseline"):
        load_baseline("enlightengan", tmp_path / "x.pt")


def test_baseline_variant_runs_through_evaluation_loader(tmp_path: Path) -> None:
    torch.save(RUAS().state_dict(), tmp_path / "ruas.pt")
    variant = {"baseline": "ruas", "weights": str(tmp_path / "ruas.pt")}
    model = load_variant(variant, {"features": 32, "iterations": 8}, "cpu")
    image = np.random.default_rng(0).random((20, 24, 3), dtype=np.float32) * 0.2
    out = enhance_array(model, image)
    assert out.shape == image.shape and out.dtype == np.float32
