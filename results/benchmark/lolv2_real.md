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
| gamma | gamma=0.25 | 17.57 ± 2.52 | 0.623 ± 0.111 | 20.87 | 0.646 | 0.426 | 6.61 | 0.426 | 8.0 | – | 0 |
| hist_eq | luma (YCrCb) | 12.98 ± 2.47 | 0.418 ± 0.135 | 19.71 | 0.543 | 0.551 | 15.12 | 0.519 | 5.0 | – | 0 |
| clahe | clip=32.0, tile=2 | 14.96 ± 2.76 | 0.427 ± 0.114 | 18.79 | 0.507 | 0.556 | 15.23 | 0.450 | 6.1 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 14.80 ± 3.07 | 0.477 ± 0.123 | 20.60 | 0.570 | 0.427 | 13.37 | 0.485 | 249.8 | 12.0 | 79,416 |
| zerodce_paper | E=0.6, paper loss equations and weights | 14.84 ± 3.21 | 0.495 ± 0.115 | 20.61 | 0.572 | 0.405 | 11.56 | 0.461 | 261.2 | 12.0 | 79,416 |
| zerodce_paper_e045 | E=0.45, paper loss equations (ablation: mean brightness of training references) | 15.40 ± 1.57 | 0.459 ± 0.143 | 17.49 | 0.501 | 0.519 | 14.19 | 0.418 | 261.4 | 12.2 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 15.88 ± 3.91 | 0.716 ± 0.083 | 22.13 | 0.760 | 0.414 | 0.91 | 0.485 | 275.1 | – | 79,416 |
| zerodcepp | Zero-DCE++, full-resolution curves | 16.33 ± 3.17 | 0.524 ± 0.121 | 21.10 | 0.568 | 0.363 | 10.72 | 0.408 | 411.6 | 12.6 | 10,561 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 16.34 ± 3.12 | 0.523 ± 0.121 | 20.93 | 0.565 | 0.363 | 10.65 | 0.405 | 14.4 | 4.5 | 10,561 |
| zerodce_n2n_nogain | Zero-DCE + N2N denoiser without gain map (ablation) | 15.85 ± 3.90 | 0.741 ± 0.066 | 22.41 | 0.807 | 0.241 | 2.32 | 0.486 | 569.9 | 28.9 | 165,195 |
| zerodce_noise_aware | Zero-DCE + gain-conditioned N2N denoiser (proposed) | 15.83 ± 3.89 | 0.743 ± 0.066 | 22.38 | 0.808 | 0.243 | 2.20 | 0.486 | 490.1 | 28.6 | 166,491 |
| zerodce_noise_aware_n2nsel | Proposed, checkpoint by full val N2N loss (old rule: epoch 1) | 15.16 ± 3.23 | 0.497 ± 0.120 | 20.95 | 0.580 | 0.370 | 10.99 | 0.482 | 487.9 | 28.5 | 166,491 |
| zerodcepp_noise_aware | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) | 17.02 ± 3.61 | 0.753 ± 0.082 | 22.27 | 0.792 | 0.240 | 1.76 | 0.406 | 238.5 | 20.5 | 97,636 |
| sci | SCI (CVPR 2022), official medium.pt (trained mainly on LOL and LSRW) | 17.36 ± 4.79 | 0.536 ± 0.165 | 19.51 | 0.510 | 0.307 | 7.93 | 0.252 | 7.7 | 4.6 | 258 |
| ruas | RUAS (CVPR 2021), official lol.pt (3 IEM stages + NRM denoiser) | 15.35 ± 3.44 | 0.490 ± 0.112 | 18.94 | 0.509 | 0.309 | 7.40 | 0.336 | 110.7 | 14.8 | 3,438 |
| zerodce_last | Zero-DCE, last epoch (200) instead of best validation PSNR | 12.87 ± 3.08 | 0.448 ± 0.123 | 20.16 | 0.576 | 0.474 | 14.37 | 0.550 | 269.8 | 13.3 | 79,416 |
| zerodcepp_last_s4 | Zero-DCE++ (1/4), last epoch (200) | 12.21 ± 1.82 | 0.439 ± 0.137 | 18.52 | 0.567 | 0.477 | 15.53 | 0.546 | 14.9 | 4.9 | 10,561 |
| zerodce_last_noise_aware | Fully reference-free: Zero-DCE last epoch + gain denoiser (n2n_rec) | 13.96 ± 4.09 | 0.718 ± 0.075 | 22.02 | 0.815 | 0.265 | 2.56 | 0.550 | 504.7 | 30.5 | 166,491 |
| zerodcepp_last_noise_aware | Fully reference-free, fast: Zero-DCE++ (1/4) last epoch + gain denoiser | 13.12 ± 2.41 | 0.702 ± 0.068 | 19.94 | 0.805 | 0.273 | 2.84 | 0.546 | 261.6 | 21.5 | 97,636 |
