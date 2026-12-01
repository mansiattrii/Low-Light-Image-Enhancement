# Results on LOL-v2 Synthetic test (100 pairs) (cross-dataset, nothing tuned on it)

- Images: 100 (first image 384x384)
- PSNR (dB) and SSIM on 8-bit RGB, data range [0, 1]; SSIM with an 11x11 Gaussian window (sigma 1.5), averaged over channels. Mean ± sample std over images.
- Brightness: mean output intensity in [0, 1]; the reference images average 0.482.
- GT-mean: PSNR/SSIM after scaling each output so its mean brightness matches the reference (removes the global brightness difference). LPIPS: AlexNet perceptual distance, lower is better (– when the lpips package is not installed).
- Noise σ: estimated noise in 8-bit levels from the finest Haar diagonal detail, no reference needed; the references average 2.48. Values far below the references mean lost texture.
- Time: wall-clock time of the enhancement call only (no file I/O), fastest of 1 runs per image after a warm-up call, averaged over images.
- Machine: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows, 8 PyTorch threads; GPU: NVIDIA GeForce RTX 3060 Laptop GPU. Python 3.11.9, PyTorch 2.14.1+cu130, OpenCV 5.0.0, scikit-image 0.26.0
- Generated: 2026-12-02 by `python -m src.benchmark`

| Method | Settings | PSNR (dB) ↑ | SSIM ↑ | GT-mean PSNR ↑ | GT-mean SSIM ↑ | LPIPS ↓ | Noise σ | Brightness | CPU ms / image | GPU ms / image | Learned params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gamma | gamma=0.25 | 17.48 ± 3.99 | 0.801 ± 0.108 | 20.02 | 0.804 | 0.225 | 1.52 | 0.571 | 5.1 | – | 0 |
| hist_eq | luma (YCrCb) | 15.73 ± 3.65 | 0.740 ± 0.124 | 18.43 | 0.776 | 0.302 | 3.31 | 0.496 | 3.3 | – | 0 |
| clahe | clip=32.0, tile=2 | 14.69 ± 2.42 | 0.704 ± 0.092 | 16.60 | 0.731 | 0.340 | 3.61 | 0.457 | 4.3 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 15.31 ± 4.79 | 0.787 ± 0.124 | 20.67 | 0.842 | 0.220 | 2.51 | 0.642 | 146.2 | 7.4 | 79,416 |
| zerodce_paper | E=0.6, paper loss equations and weights | 13.62 ± 4.19 | 0.746 ± 0.135 | 19.32 | 0.797 | 0.304 | 1.79 | 0.656 | 132.1 | 7.5 | 79,416 |
| zerodce_paper_e045 | E=0.45, paper loss equations (ablation: mean brightness of training references) | 17.12 ± 3.11 | 0.796 ± 0.110 | 19.28 | 0.822 | 0.225 | 3.20 | 0.537 | 132.5 | 7.4 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 15.31 ± 4.81 | 0.700 ± 0.125 | 20.29 | 0.722 | 0.400 | 0.40 | 0.642 | 134.6 | – | 79,416 |
| zerodcepp | Zero-DCE++, full-resolution curves | 15.32 ± 4.29 | 0.792 ± 0.120 | 20.40 | 0.833 | 0.227 | 2.18 | 0.609 | 218.7 | 8.0 | 10,561 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 15.34 ± 4.23 | 0.790 ± 0.120 | 20.30 | 0.830 | 0.227 | 2.17 | 0.606 | 9.6 | 4.3 | 10,561 |
| zerodce_n2n_nogain | Zero-DCE + N2N denoiser without gain map (ablation) | 15.41 ± 4.89 | 0.786 ± 0.119 | 20.73 | 0.823 | 0.259 | 1.20 | 0.642 | 316.4 | 16.7 | 165,195 |
| zerodce_noise_aware | Zero-DCE + gain-conditioned N2N denoiser (proposed) | 15.38 ± 4.87 | 0.784 ± 0.120 | 20.69 | 0.821 | 0.263 | 1.20 | 0.642 | 323.9 | 18.0 | 166,491 |
| zerodce_noise_aware_n2nsel | Proposed, checkpoint by full val N2N loss (old rule: epoch 1) | 15.52 ± 4.89 | 0.783 ± 0.127 | 20.72 | 0.827 | 0.231 | 2.34 | 0.638 | 296.1 | 17.6 | 166,491 |
| zerodcepp_noise_aware | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) | 15.35 ± 4.23 | 0.766 ± 0.116 | 20.20 | 0.795 | 0.284 | 0.95 | 0.606 | 141.8 | 13.8 | 97,636 |
