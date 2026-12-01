"""Train the gain-conditioned denoiser on top of a frozen, trained curve network.

Stage 2 of noise-aware Zero-DCE. The curve network (Zero-DCE or Zero-DCE++, trained with
``src.train``) is frozen; every training crop is enhanced by it, and the denoiser learns to
remove the amplified noise with the Neighbor2Neighbor loss. No reference image is used for
training, and by default none is used for choosing the checkpoint either: the best epoch is
the one with the lowest Neighbor2Neighbor loss on the validation images. PSNR/SSIM against
the references are logged for analysis only.

Usage:
    python -m src.train_denoiser --config config.yaml
    python -m src.train_denoiser --no-gain --output-dir checkpoints/denoiser_nogain  # ablation
    python -m src.train_denoiser --enhancer-weights weights/zerodcepp.pth --enhancer-arch dce++ \
        --output-dir checkpoints/denoiser_pp

Training resumes automatically from ``<output-dir>/last.pth`` if it exists.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data import LowLightCrops, list_pairs, load_pair, split_train_val, to_tensor
from src.metrics import noise_sigma, psnr_ssim
from src.noise_aware import (
    GainDenoiser,
    NoiseAwareZeroDCE,
    neighbor2neighbor_loss,
    save_denoiser,
)
from src.train import save_checkpoint, seed_everything, write_history_csv
from src.zerodce import count_parameters, load_model

# n2n_rec = lowest validation N2N reconstruction term (default); n2n = full N2N loss with the
# final gamma, whose regularization term is zero for an identity mapping, so it favours the
# barely trained first epochs (docs/run_log.md); psnr = validation PSNR (uses references).
SELECTION = ("n2n_rec", "n2n", "psnr")


def enhancer_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Weights and architecture of the frozen curve network (``noise_aware.enhancer``)."""
    zcfg = config["zerodce"]
    ecfg = config["noise_aware"].get("enhancer", {})
    return {
        "weights": ecfg.get("weights", config["paths"]["weights"]),
        "arch": ecfg.get("arch", zcfg.get("arch", "dce")),
        "scale_factor": ecfg.get("scale_factor", zcfg.get("scale_factor", 1)),
    }


@torch.no_grad()
def validate(
    model: NoiseAwareZeroDCE,
    images: list[tuple[np.ndarray, np.ndarray]],
    gamma: float,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Neighbor2Neighbor loss (zero-reference) and PSNR/SSIM/noise of the full pipeline.

    ``val_n2n`` is the full loss with ``gamma``; ``val_n2n_rec`` its reconstruction term alone.
    The neighbour sampling uses a fixed seed, so the losses are comparable across epochs.
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    losses, recs, psnrs, ssims, sigmas = [], [], [], [], []
    for low, high in images:
        x = to_tensor(low).unsqueeze(0).to(device)
        enhanced, gain = model.enhance_and_gain(x)
        gain_in = gain if model.denoiser.use_gain else None
        loss, terms = neighbor2neighbor_loss(model.denoiser, enhanced, gain_in, gamma, generator)
        losses.append(loss.item())
        recs.append(terms["reconstruction"])
        output = model.denoiser(enhanced, gain_in).clamp(0, 1)
        output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        p, s = psnr_ssim(output, high)
        psnrs.append(p)
        ssims.append(s)
        sigmas.append(noise_sigma(output))
    return {
        "val_n2n": float(np.mean(losses)),
        "val_n2n_rec": float(np.mean(recs)),
        "val_psnr": float(np.mean(psnrs)),
        "val_ssim": float(np.mean(ssims)),
        "val_noise_sigma": float(np.mean(sigmas)),
    }


def plot_history(history: list[dict[str, float]], path: Path) -> None:
    """Training/validation loss, validation PSNR and SSIM, and output noise per epoch."""
    epochs = [h["epoch"] for h in history]
    train_color, val_color = "#2a78d6", "#eb6834"
    fig = Figure(figsize=(13, 3.6), layout="constrained")
    loss_ax, psnr_ax, ssim_ax, noise_ax = fig.subplots(1, 4)
    loss_ax.plot(epochs, [h["train_loss"] for h in history], color=train_color, lw=2, label="train")
    loss_ax.plot(epochs, [h["val_n2n"] for h in history], color=val_color, lw=2, label="validation")
    loss_ax.set_title("Neighbor2Neighbor loss")
    loss_ax.legend(frameon=False)
    psnr_ax.plot(epochs, [h["val_psnr"] for h in history], color=val_color, lw=2)
    psnr_ax.set_title("Validation PSNR (dB)")
    ssim_ax.plot(epochs, [h["val_ssim"] for h in history], color=val_color, lw=2)
    ssim_ax.set_title("Validation SSIM")
    noise_ax.plot(epochs, [h["val_noise_sigma"] for h in history], color=val_color, lw=2)
    noise_ax.set_title("Output noise σ (8-bit levels)")
    for ax in fig.axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=120)


def train_denoiser(
    config: dict[str, Any],
    data_root: str | None = None,
    output_dir: str | None = None,
    epochs: int | None = None,
    device: str | None = None,
    num_workers: int | None = None,
) -> list[dict[str, float]]:
    """Run (or resume) denoiser training and return the per-epoch history."""
    paths, ncfg = config["paths"], config["noise_aware"]
    tcfg, dcfg = ncfg["train"], ncfg["denoiser"]
    data_root = data_root or paths["data_root"]
    out = Path(output_dir or tcfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    epochs = epochs or tcfg["epochs"]
    num_workers = tcfg["num_workers"] if num_workers is None else num_workers
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed = config["seed"]
    selection = tcfg.get("select_by", "n2n_rec")
    if selection not in SELECTION:
        raise ValueError(f"select_by must be one of {SELECTION}, got {selection!r}")
    enhancer_cfg = enhancer_settings(config)
    with open(out / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {**config, "run": {"epochs": epochs, "device": str(dev), "enhancer": enhancer_cfg}},
            f,
            sort_keys=False,
        )

    pairs = list_pairs(data_root, paths["train_subset"])
    train_pairs, val_pairs = split_train_val(
        pairs, paths["val_split_file"], config["data"]["val_size"], seed
    )
    train_set = LowLightCrops(train_pairs, tcfg["crop_size"], augment=True)
    val_images = [load_pair(p) for p in val_pairs]

    seed_everything(seed)
    zcfg = config["zerodce"]
    enhancer = load_model(
        enhancer_cfg["weights"],
        dev,
        zcfg["features"],
        zcfg["iterations"],
        enhancer_cfg["arch"],
        enhancer_cfg["scale_factor"],
    )
    enhancer.requires_grad_(False)
    denoiser = GainDenoiser(dcfg["features"], dcfg["depth"], dcfg["use_gain"]).to(dev)
    model = NoiseAwareZeroDCE(enhancer, denoiser)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=tcfg["lr"])
    # Step decay at half and three quarters of training, as in Neighbor2Neighbor.
    milestones = [max(1, epochs // 2), max(1, 3 * epochs // 4)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.5)

    history: list[dict[str, float]] = []
    start_epoch, best_score = 1, float("inf")
    last_path = out / "last.pth"
    if last_path.exists():
        state = torch.load(last_path, map_location=dev, weights_only=False)
        denoiser.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_score = state["history"], state["best_score"]
        start_epoch = state["epoch"] + 1
        print(f"Resumed from {last_path} at epoch {start_epoch}")

    print(
        f"Device: {dev} | denoiser params: {count_parameters(denoiser):,} | "
        f"gain conditioning: {dcfg['use_gain']} | enhancer: {enhancer_cfg['arch']} "
        f"({enhancer_cfg['weights']}) | train: {len(train_pairs)} | val: {len(val_pairs)} | "
        f"epochs: {epochs} | select by: {selection}"
    )

    generator = torch.Generator()
    loader = DataLoader(
        train_set,
        batch_size=tcfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=dev.type == "cuda",
        generator=generator,
    )

    for epoch in range(start_epoch, epochs + 1):
        torch.manual_seed(seed + epoch)
        generator.manual_seed(seed + epoch)
        # The regularization weight grows linearly over training (Neighbor2Neighbor).
        gamma = tcfg["gamma_max"] * epoch / epochs

        denoiser.train()
        start = time.perf_counter()
        sums = {"loss": 0.0, "reconstruction": 0.0, "regularization": 0.0}
        for batch in tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            batch = batch.to(dev, non_blocking=True)
            with torch.no_grad():
                enhanced, gain = model.enhance_and_gain(batch)
            loss, terms = neighbor2neighbor_loss(
                denoiser, enhanced, gain if dcfg["use_gain"] else None, gamma
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sums["loss"] += loss.item()
            for name, value in terms.items():
                sums[name] += value
        scheduler.step()

        n = len(loader)
        record = {
            "epoch": epoch,
            "gamma": gamma,
            "train_loss": sums["loss"] / n,
            "train_reconstruction": sums["reconstruction"] / n,
            "train_regularization": sums["regularization"] / n,
            # Validation uses the final gamma so the loss is comparable across epochs.
            **validate(model, val_images, tcfg["gamma_max"], dev, seed),
            "seconds": time.perf_counter() - start,
        }
        history.append(record)

        score = {
            "n2n_rec": record["val_n2n_rec"],
            "n2n": record["val_n2n"],
            "psnr": -record["val_psnr"],
        }[selection]
        is_best = score < best_score
        if is_best:
            best_score = score
            save_checkpoint(
                out / "best.pth",
                {"model": denoiser.state_dict(), "arch": denoiser.arch(), "epoch": epoch},
            )
            save_denoiser(out / "denoiser.pth", denoiser)
        save_checkpoint(
            last_path,
            {
                "model": denoiser.state_dict(),
                "arch": denoiser.arch(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_score": best_score,
                "history": history,
            },
        )
        write_history_csv(history, out / "history.csv")
        plot_history(history, out / "loss_curves.png")

        print(
            f"Epoch {epoch:3d} | train {record['train_loss']:.5f} | "
            f"val N2N {record['val_n2n']:.5f} (rec {record['val_n2n_rec']:.5f}) | "
            f"PSNR {record['val_psnr']:.2f} | "
            f"SSIM {record['val_ssim']:.3f} | noise {record['val_noise_sigma']:.2f} | "
            f"{record['seconds']:.0f}s" + ("  *best*" if is_best else "")
        )

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the gain-conditioned denoiser.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", help="Override paths.data_root")
    parser.add_argument("--output-dir", help="Override noise_aware.train.output_dir")
    parser.add_argument("--epochs", type=int, help="Override noise_aware.train.epochs")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--num-workers", type=int, help="Override noise_aware.train.num_workers")
    parser.add_argument(
        "--no-gain", action="store_true", help="Ablation: do not give the denoiser the gain map"
    )
    parser.add_argument("--enhancer-weights", help="Override noise_aware.enhancer.weights")
    parser.add_argument("--enhancer-arch", choices=["dce", "dce++"])
    parser.add_argument("--enhancer-scale-factor", type=int)
    parser.add_argument("--select-by", choices=SELECTION, help="Checkpoint selection criterion")
    args = parser.parse_args()

    config = load_config(args.config)
    ncfg = config["noise_aware"]
    ecfg = ncfg.setdefault("enhancer", {})
    if args.no_gain:
        ncfg["denoiser"]["use_gain"] = False
    if args.enhancer_weights:
        ecfg["weights"] = args.enhancer_weights
    if args.enhancer_arch:
        ecfg["arch"] = args.enhancer_arch
    if args.enhancer_scale_factor:
        ecfg["scale_factor"] = args.enhancer_scale_factor
    if args.select_by:
        ncfg["train"]["select_by"] = args.select_by
    train_denoiser(
        config, args.data_root, args.output_dir, args.epochs, args.device, args.num_workers
    )


if __name__ == "__main__":
    main()
