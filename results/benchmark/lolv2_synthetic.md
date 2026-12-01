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
| gamma | gamma=0.25 | 17.48 ± 3.99 | 0.801 ± 0.108 | 20.02 | 0.804 | 0.225 | 1.52 | 0.571 | 5.2 | – | 0 |
| hist_eq | luma (YCrCb) | 15.73 ± 3.65 | 0.740 ± 0.124 | 18.43 | 0.776 | 0.302 | 3.31 | 0.496 | 3.3 | – | 0 |
| clahe | clip=32.0, tile=2 | 14.69 ± 2.42 | 0.704 ± 0.092 | 16.60 | 0.731 | 0.340 | 3.61 | 0.457 | 4.3 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 15.31 ± 4.79 | 0.787 ± 0.124 | 20.67 | 0.842 | 0.220 | 2.51 | 0.642 | 146.5 | 8.6 | 79,416 |
| zerodce_paper | E=0.6, paper loss equations and weights | 13.62 ± 4.19 | 0.746 ± 0.135 | 19.32 | 0.797 | 0.304 | 1.79 | 0.656 | 144.6 | 7.8 | 79,416 |
| zerodce_paper_e045 | E=0.45, paper loss equations (ablation: mean brightness of training references) | 17.12 ± 3.11 | 0.796 ± 0.110 | 19.28 | 0.822 | 0.225 | 3.20 | 0.537 | 145.6 | 8.8 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 15.31 ± 4.81 | 0.700 ± 0.125 | 20.29 | 0.722 | 0.400 | 0.40 | 0.642 | 147.1 | – | 79,416 |
| zerodcepp | Zero-DCE++, full-resolution curves | 15.32 ± 4.29 | 0.792 ± 0.120 | 20.40 | 0.833 | 0.227 | 2.18 | 0.609 | 233.8 | 8.1 | 10,561 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 15.34 ± 4.23 | 0.790 ± 0.120 | 20.30 | 0.830 | 0.227 | 2.17 | 0.606 | 9.1 | 4.5 | 10,561 |
| zerodce_n2n_nogain | Zero-DCE + N2N denoiser without gain map (ablation) | 15.41 ± 4.89 | 0.786 ± 0.119 | 20.73 | 0.823 | 0.259 | 1.20 | 0.642 | 299.0 | 18.3 | 165,195 |
| zerodce_noise_aware | Zero-DCE + gain-conditioned N2N denoiser (proposed) | 15.38 ± 4.87 | 0.784 ± 0.120 | 20.69 | 0.821 | 0.263 | 1.20 | 0.642 | 300.2 | 17.5 | 166,491 |
| zerodce_noise_aware_n2nsel | Proposed, checkpoint by full val N2N loss (old rule: epoch 1) | 15.52 ± 4.89 | 0.783 ± 0.127 | 20.72 | 0.827 | 0.231 | 2.34 | 0.638 | 287.4 | 18.0 | 166,491 |
| zerodcepp_noise_aware | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) | 15.35 ± 4.23 | 0.766 ± 0.116 | 20.20 | 0.795 | 0.284 | 0.95 | 0.606 | 129.6 | 12.9 | 97,636 |
| sci | SCI (CVPR 2022), official medium.pt (trained mainly on LOL and LSRW) | 15.43 ± 3.43 | 0.750 ± 0.131 | 18.73 | 0.790 | 0.233 | 2.26 | 0.498 | 3.0 | 3.3 | 258 |
| ruas | RUAS (CVPR 2021), official lol.pt (3 IEM stages + NRM denoiser) | 13.41 ± 3.51 | 0.646 ± 0.121 | 17.88 | 0.697 | 0.364 | 1.26 | 0.588 | 36.7 | 9.4 | 3,438 |
| zerodce_last | Zero-DCE, last epoch (200) instead of best validation PSNR | 13.47 ± 4.43 | 0.753 ± 0.135 | 19.33 | 0.819 | 0.266 | 2.39 | 0.687 | 110.3 | 8.7 | 79,416 |
| zerodcepp_last_s4 | Zero-DCE++ (1/4), last epoch (200) | 14.18 ± 2.82 | 0.758 ± 0.126 | 17.16 | 0.816 | 0.248 | 3.13 | 0.605 | 7.7 | 4.1 | 10,561 |
| zerodce_last_noise_aware | Fully reference-free: Zero-DCE last epoch + gain denoiser (n2n_rec) | 13.60 ± 4.54 | 0.756 ± 0.131 | 19.39 | 0.799 | 0.305 | 1.25 | 0.687 | 228.3 | 16.5 | 166,491 |
| zerodcepp_last_noise_aware | Fully reference-free, fast: Zero-DCE++ (1/4) last epoch + gain denoiser | 14.32 ± 2.88 | 0.769 ± 0.116 | 17.25 | 0.809 | 0.291 | 1.61 | 0.605 | 106.6 | 12.2 | 97,636 |
