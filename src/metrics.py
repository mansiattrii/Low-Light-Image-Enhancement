"""Full-reference image quality metrics shared by tuning and evaluation."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.data import to_uint8


def psnr_ssim(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return (PSNR in dB, SSIM) between two RGB images in [0, 1].

    The prediction is quantized to 8 bits first so every method is scored on the
    image it would actually save, exactly like the 8-bit ground truth.
    SSIM uses the settings of Wang et al. (2004): an 11x11 Gaussian window with
    sigma 1.5 and population covariance, averaged over the three RGB channels.
    """
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: {prediction.shape} vs {target.shape}")
    pred = to_uint8(prediction).astype(np.float64) / 255.0
    gt = to_uint8(target).astype(np.float64) / 255.0
    psnr = peak_signal_noise_ratio(gt, pred, data_range=1.0)
    ssim = structural_similarity(
        gt,
        pred,
        data_range=1.0,
        channel_axis=-1,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    return float(psnr), float(ssim)


def noise_sigma(image: np.ndarray) -> float:
    """Estimated noise standard deviation of an image in [0, 1], in 8-bit levels.

    Donoho's wavelet estimate: the finest diagonal Haar detail of a smooth image is close to
    zero, so its spread is mostly noise, and ``median(|d|) / 0.6745`` estimates the noise
    standard deviation while ignoring the few large values at edges. Averaged over channels.
    It needs no reference, so it measures noise rather than closeness to the reference;
    strong texture also counts as "noise", so compare pipelines on the same images.
    Computed before 8-bit rounding: on very smooth outputs most rounded details are exactly
    zero, and the median would collapse to 0.
    """
    x = np.clip(image, 0.0, 1.0).astype(np.float64) * 255.0
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2
    x = x[:h, :w]
    # Orthonormal Haar diagonal detail of each 2x2 block: (a - b - c + d) / 2.
    diagonal = (x[0::2, 0::2] - x[0::2, 1::2] - x[1::2, 0::2] + x[1::2, 1::2]) / 2.0
    sigmas = np.median(np.abs(diagonal), axis=(0, 1)) / 0.6745
    return float(sigmas.mean())


def gt_mean_scale(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Scale ``prediction`` so its mean intensity equals the target's, then clip to [0, 1].

    The "GT-mean" protocol of low-light papers: a zero-reference method cannot know how
    bright the reference photo was, so this removes the global brightness difference and
    scores structure, colour and noise only.
    """
    mean = float(np.clip(prediction, 0.0, 1.0).mean())
    if mean <= 0.0:
        return np.clip(prediction, 0.0, 1.0)
    return np.clip(prediction * (float(target.mean()) / mean), 0.0, 1.0)


def psnr_ssim_gt_mean(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """PSNR and SSIM after matching the prediction's mean brightness to the target's."""
    return psnr_ssim(gt_mean_scale(prediction, target), target)


class LPIPS:
    """LPIPS perceptual distance (Zhang et al., 2018; AlexNet), lower is more similar.

    Optional: needs the ``lpips`` package (requirements-research.txt), which downloads the
    AlexNet weights on first use. ``LPIPS.create()`` returns None when it is unavailable.
    """

    def __init__(self, device: str = "cpu") -> None:
        import lpips
        import torch

        self._torch = torch
        self.device = device
        self.model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @classmethod
    def create(cls, device: str = "cpu") -> LPIPS | None:
        try:
            return cls(device)
        except Exception as error:  # missing package or weights download failed
            print(f"LPIPS unavailable ({type(error).__name__}: {error}); skipping it")
            return None

    def __call__(self, prediction: np.ndarray, target: np.ndarray) -> float:
        torch = self._torch

        def tensor(image: np.ndarray) -> torch.Tensor:
            x = torch.from_numpy(to_uint8(image).astype(np.float32) / 255.0)
            return (x.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)

        with torch.no_grad():
            return float(self.model(tensor(prediction), tensor(target)).item())
