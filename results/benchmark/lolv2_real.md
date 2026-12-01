# Results on LOL-v2 Real_captured test (100 pairs) (cross-dataset, nothing tuned on it)

- Images: 100 (first image 600x400)
- PSNR (dB) and SSIM on 8-bit RGB, data range [0, 1]; SSIM with an 11x11 Gaussian window (sigma 1.5), averaged over channels. Mean ± sample std over images.
- Brightness: mean output intensity in [0, 1]; the reference images average 0.369.
- GT-mean: PSNR/SSIM after scaling each output so its mean brightness matches the reference (removes the global brightness difference). LPIPS: AlexNet perceptual distance, lower is better (– when the lpips package is not installed).
- Noise σ: estimated noise in 8-bit levels from the finest Haar diagonal detail, no reference needed; the references average 2.31. Values far below the references mean lost texture.
- Time: wall-clock time of the enhancement call only (no file I/O), fastest of 1 runs per image after a warm-up call, averaged over images.
- Machine: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows, 8 PyTorch threads; GPU: NVIDIA GeForce RTX 3060 Laptop GPU. Python 3.11.9, PyTorch 2.14.1+cu130, OpenCV 5.0.0, scikit-image 0.26.0
- Generated: 2026-12-02 by `python -m src.benchmark`

| Method | Settings | PSNR (dB) ↑ | SSIM ↑ | GT-mean PSNR ↑ | GT-mean SSIM ↑ | LPIPS ↓ | Noise σ | Brightness | CPU ms / image | GPU ms / image | Learned params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gamma | gamma=0.25 | 17.57 ± 2.52 | 0.623 ± 0.111 | 20.87 | 0.646 | 0.426 | 6.61 | 0.426 | 8.5 | – | 0 |
| hist_eq | luma (YCrCb) | 12.98 ± 2.47 | 0.418 ± 0.135 | 19.71 | 0.543 | 0.551 | 15.12 | 0.519 | 5.2 | – | 0 |
| clahe | clip=32.0, tile=2 | 14.96 ± 2.76 | 0.427 ± 0.114 | 18.79 | 0.507 | 0.556 | 15.23 | 0.450 | 6.1 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 14.80 ± 3.07 | 0.477 ± 0.123 | 20.60 | 0.570 | 0.427 | 13.37 | 0.485 | 259.5 | 12.9 | 79,416 |
| zerodce_paper | E=0.6, paper loss equations and weights | 14.84 ± 3.21 | 0.495 ± 0.115 | 20.61 | 0.572 | 0.405 | 11.56 | 0.461 | 298.9 | 13.5 | 79,416 |
| zerodce_paper_e045 | E=0.45, paper loss equations (ablation: mean brightness of training references) | 15.40 ± 1.57 | 0.459 ± 0.143 | 17.49 | 0.501 | 0.519 | 14.19 | 0.418 | 277.9 | 13.2 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 15.88 ± 3.91 | 0.716 ± 0.083 | 22.13 | 0.760 | 0.414 | 0.91 | 0.485 | 291.1 | – | 79,416 |
| zerodcepp | Zero-DCE++, full-resolution curves | 16.33 ± 3.17 | 0.524 ± 0.121 | 21.10 | 0.568 | 0.363 | 10.72 | 0.408 | 414.6 | 12.8 | 10,561 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 16.34 ± 3.12 | 0.523 ± 0.121 | 20.93 | 0.565 | 0.363 | 10.65 | 0.405 | 15.7 | 6.0 | 10,561 |
| zerodce_n2n_nogain | Zero-DCE + N2N denoiser without gain map (ablation) | 15.85 ± 3.90 | 0.741 ± 0.066 | 22.41 | 0.807 | 0.241 | 2.32 | 0.486 | 515.4 | 28.0 | 165,195 |
| zerodce_noise_aware | Zero-DCE + gain-conditioned N2N denoiser (proposed) | 15.83 ± 3.89 | 0.743 ± 0.066 | 22.38 | 0.808 | 0.243 | 2.20 | 0.486 | 492.1 | 28.9 | 166,491 |
| zerodce_noise_aware_n2nsel | Proposed, checkpoint by full val N2N loss (old rule: epoch 1) | 15.16 ± 3.23 | 0.497 ± 0.120 | 20.95 | 0.580 | 0.370 | 10.99 | 0.482 | 495.8 | 29.1 | 166,491 |
| zerodcepp_noise_aware | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) | 17.02 ± 3.61 | 0.753 ± 0.082 | 22.27 | 0.792 | 0.240 | 1.76 | 0.406 | 238.3 | 20.9 | 97,636 |
