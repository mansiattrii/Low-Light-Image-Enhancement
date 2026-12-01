import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from src.benchmark import available_datasets, evaluate_unpaired
from src.data import list_images, list_pairs_in_dirs
from src.evaluate import Method, evaluate_method, post_filtered
from src.metrics import gt_mean_scale, psnr_ssim_gt_mean
from src.noise_aware import load_denoiser
from src.train import train
from src.train_denoiser import train_denoiser
from src.zerodce import DCENet, init_weights, load_model


def _write(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


@pytest.fixture
def tiny_config(tmp_path: Path) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    for i in range(6):
        for kind, scale in (("low", 40), ("high", 200)):
            image = rng.integers(0, scale, (40, 48, 3), dtype=np.uint8)
            _write(tmp_path / "LOL" / "our485" / kind / f"{i}.png", image)
    torch.manual_seed(0)
    curve = DCENet()
    init_weights(curve)
    torch.save(curve.state_dict(), tmp_path / "curve.pth")
    return {
        "seed": 1,
        "paths": {
            "data_root": str(tmp_path / "LOL"),
            "train_subset": "our485",
            "val_split_file": str(tmp_path / "val.txt"),
            "weights": str(tmp_path / "curve.pth"),
        },
        "data": {"val_size": 2},
        "zerodce": {
            "arch": "dce",
            "scale_factor": 1,
            "features": 32,
            "iterations": 8,
            "exposure_level": 0.6,
            "exposure_patch": 16,
            "spatial_region": 4,
            "loss_formulation": "official",
            "official_loss_weights": {
                "spatial": 1.0,
                "exposure": 10.0,
                "color": 5.0,
                "illumination": 200.0,
            },
        },
        "train": {
            "output_dir": str(tmp_path / "ckpt"),
            "crop_size": 32,
            "batch_size": 2,
            "epochs": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "grad_clip_norm": 0.1,
            "num_workers": 0,
        },
        "noise_aware": {
            "enhancer": {},
            "denoiser": {"features": 8, "depth": 3, "use_gain": True},
            "train": {
                "output_dir": str(tmp_path / "den"),
                "crop_size": 32,
                "batch_size": 2,
                "epochs": 2,
                "lr": 1e-3,
                "gamma_max": 2.0,
                "select_by": "n2n",
                "num_workers": 0,
            },
        },
    }


def test_train_zero_dce_pp(tiny_config: dict[str, Any]) -> None:
    config = copy.deepcopy(tiny_config)
    config["zerodce"]["arch"] = "dce++"
    history = train(config, device="cpu")
    assert len(history) == 2 and all(np.isfinite(h["train_loss"]) for h in history)
    out = Path(config["train"]["output_dir"])
    model = load_model(out / "zerodce.pth", arch="dce++", scale_factor=2)
    with torch.no_grad():
        assert model(torch.rand(1, 3, 20, 30))[0].shape == (1, 3, 20, 30)


@pytest.mark.parametrize("use_gain", [True, False])
def test_train_denoiser_writes_outputs_and_resumes(
    tiny_config: dict[str, Any], use_gain: bool
) -> None:
    config = copy.deepcopy(tiny_config)
    config["noise_aware"]["denoiser"]["use_gain"] = use_gain
    out = Path(config["noise_aware"]["train"]["output_dir"])
    history = train_denoiser(config, device="cpu")
    assert [h["epoch"] for h in history] == [1, 2]
    for h in history:
        assert all(np.isfinite(h[k]) for k in ("train_loss", "val_n2n", "val_psnr"))
    for name in ("last.pth", "best.pth", "denoiser.pth", "history.csv", "loss_curves.png"):
        assert (out / name).exists(), name
    assert load_denoiser(out / "denoiser.pth").use_gain is use_gain

    resumed = train_denoiser(config, epochs=3, device="cpu")
    assert [h["epoch"] for h in resumed] == [1, 2, 3]
    assert resumed[:2] == history


def test_train_denoiser_selects_by_reconstruction_term(tiny_config: dict[str, Any]) -> None:
    config = copy.deepcopy(tiny_config)
    config["noise_aware"]["train"]["select_by"] = "n2n_rec"
    out = Path(config["noise_aware"]["train"]["output_dir"])
    history = train_denoiser(config, epochs=3, device="cpu")
    for h in history:
        assert np.isfinite(h["val_n2n_rec"])
        # The full N2N loss adds gamma * regularization (>= 0) to the reconstruction term.
        assert h["val_n2n_rec"] <= h["val_n2n"] + 1e-9
    best_epoch = min(history, key=lambda h: h["val_n2n_rec"])["epoch"]
    assert torch.load(out / "best.pth", weights_only=True)["epoch"] == best_epoch


def test_train_denoiser_rejects_unknown_selection(tiny_config: dict[str, Any]) -> None:
    config = copy.deepcopy(tiny_config)
    config["noise_aware"]["train"]["select_by"] = "ssim"
    with pytest.raises(ValueError, match="select_by"):
        train_denoiser(config, device="cpu")


def test_pairs_matched_by_trailing_number(tmp_path: Path) -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    for n in (690, 12, 7):
        _write(tmp_path / "Low" / f"low{n:05d}.png", image)
        _write(tmp_path / "Normal" / f"normal{n:05d}.png", image)
    pairs = list_pairs_in_dirs(tmp_path / "Low", tmp_path / "Normal")
    assert [p.name for p in pairs] == ["low00007.png", "low00012.png", "low00690.png"]
    assert pairs[2].high.name == "normal00690.png"

    _write(tmp_path / "Normal" / "normal00001.png", image)
    with pytest.raises(ValueError, match="unpaired"):
        list_pairs_in_dirs(tmp_path / "Low", tmp_path / "Normal")


def test_gt_mean_removes_brightness_difference() -> None:
    rng = np.random.default_rng(0)
    target = rng.uniform(0.1, 0.5, (16, 16, 3)).astype(np.float32)
    darker = target * 0.5 + rng.normal(0, 0.002, target.shape).astype(np.float32)
    assert gt_mean_scale(darker, target).mean() == pytest.approx(target.mean(), rel=1e-4)
    psnr, ssim = psnr_ssim_gt_mean(darker, target)
    assert psnr > 40 and ssim > 0.98
    assert np.array_equal(gt_mean_scale(np.zeros_like(target), target), np.zeros_like(target))


def test_evaluate_method_reports_new_metrics() -> None:
    rng = np.random.default_rng(0)
    high = rng.uniform(0.2, 0.8, (24, 24, 3)).astype(np.float32)
    images = [(high * 0.1 + rng.normal(0, 0.01, high.shape).astype(np.float32), high)]
    result = evaluate_method(Method("x2", lambda x: np.clip(x * 2, 0, 1), "-", 0), images, 0)
    assert result.psnr_gt_mean[0] > result.psnr[0]
    assert result.noise.shape == (1,) and result.lpips is None


def test_post_filter_runs_after_enhancement() -> None:
    config = {"inference": {"denoise": {"sigma_color": 1.0, "sigma_space": 2}}}
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 1, (16, 16, 3)).astype(np.float32)
    filtered = post_filtered(lambda x: x, "bilateral", config)(image)
    assert filtered.shape == image.shape and filtered.std() < image.std()
    with pytest.raises(ValueError, match="post_filter"):
        post_filtered(lambda x: x, "median", config)


def test_benchmark_unpaired(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for i in range(3):
        _write(tmp_path / "photos" / f"{i}.jpg", rng.integers(0, 60, (30, 50, 3), dtype=np.uint8))
    config = {
        "benchmark": {
            "max_side": 40,
            "datasets": {
                "mine": {"images": str(tmp_path / "photos")},
                "absent": {"images": str(tmp_path / "missing")},
            },
        }
    }
    assert list(available_datasets(config)) == ["mine"]
    assert len(list_images(tmp_path / "photos")) == 3
    methods = [Method("double", lambda x: np.clip(x * 2, 0, 1), "x2", 0)]
    spec = config["benchmark"]["datasets"]["mine"]
    evaluate_unpaired("mine", spec, methods, config, tmp_path / "out", None)
    table = (tmp_path / "out" / "mine.md").read_text(encoding="utf-8")
    assert "| double | x2 | – |" in table and "40x24" in table
    assert (tmp_path / "out" / "mine_per_image.csv").exists()
