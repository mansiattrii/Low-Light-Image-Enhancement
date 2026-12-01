# Results on eval15 (test set)

- Images: 15 (first image 600x400)
- PSNR (dB) and SSIM on 8-bit RGB, data range [0, 1]; SSIM with an 11x11 Gaussian window (sigma 1.5), averaged over channels. Mean ± sample std over images.
- Brightness: mean output intensity in [0, 1]; the reference images average 0.451.
- GT-mean: PSNR/SSIM after scaling each output so its mean brightness matches the reference (removes the global brightness difference). LPIPS: AlexNet perceptual distance, lower is better (– when the lpips package is not installed).
- Noise σ: estimated noise in 8-bit levels from the finest Haar diagonal detail, no reference needed; the references average 1.88. Values far below the references mean lost texture.
- Time: wall-clock time of the enhancement call only (no file I/O), fastest of 3 runs per image after a warm-up call, averaged over images.
- Machine: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows, 8 PyTorch threads; GPU: NVIDIA GeForce RTX 3060 Laptop GPU. Python 3.11.9, PyTorch 2.14.1+cu130, OpenCV 5.0.0, scikit-image 0.26.0
- Generated: 2026-12-02 by `python -m src.evaluate`

| Method | Settings | PSNR (dB) ↑ | SSIM ↑ | GT-mean PSNR ↑ | GT-mean SSIM ↑ | LPIPS ↓ | Noise σ | Brightness | CPU ms / image | GPU ms / image | Learned params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| input (no enhancement) | - | 7.77 ± 2.62 | 0.195 ± 0.096 | 18.75 | 0.493 | 0.560 | 1.50 | 0.059 | 0.0 | – | 0 |
| gamma | gamma=0.25 | 16.87 ± 2.83 | 0.634 ± 0.103 | 19.55 | 0.647 | 0.414 | 4.51 | 0.437 | 8.1 | – | 0 |
| hist_eq | luma (YCrCb) | 14.24 ± 3.14 | 0.419 ± 0.101 | 17.23 | 0.478 | 0.592 | 11.50 | 0.512 | 5.0 | – | 0 |
| clahe | clip=32.0, tile=2 | 14.20 ± 1.77 | 0.392 ± 0.065 | 16.29 | 0.429 | 0.624 | 12.62 | 0.467 | 5.7 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 16.88 ± 3.55 | 0.525 ± 0.112 | 20.47 | 0.576 | 0.389 | 9.88 | 0.506 | 241.1 | 12.7 | 79,416 |
| zerodce_paper | E=0.6, paper loss equations and weights | 16.64 ± 3.59 | 0.544 ± 0.117 | 20.49 | 0.593 | 0.378 | 8.81 | 0.492 | 241.8 | 12.8 | 79,416 |
| zerodce_paper_e045 | E=0.45, paper loss equations (ablation: mean brightness of training references) | 14.47 ± 2.08 | 0.469 ± 0.093 | 16.46 | 0.476 | 0.483 | 10.39 | 0.416 | 245.4 | 12.6 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 17.82 ± 4.06 | 0.745 ± 0.090 | 21.81 | 0.779 | 0.334 | 0.58 | 0.506 | 249.4 | – | 79,416 |
| zerodcepp | Zero-DCE++, full-resolution curves | 18.60 ± 4.68 | 0.561 ± 0.118 | 21.40 | 0.585 | 0.342 | 8.41 | 0.438 | 357.5 | 13.1 | 10,561 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 18.46 ± 4.53 | 0.558 ± 0.117 | 21.15 | 0.581 | 0.343 | 8.35 | 0.434 | 14.3 | 6.4 | 10,561 |
| zerodce_n2n_nogain | Zero-DCE + N2N denoiser without gain map (ablation) | 17.89 ± 4.15 | 0.764 ± 0.092 | 22.04 | 0.807 | 0.209 | 1.48 | 0.507 | 474.7 | 29.9 | 165,195 |
| zerodce_noise_aware | Zero-DCE + gain-conditioned N2N denoiser (proposed) | 17.86 ± 4.13 | 0.767 ± 0.091 | 22.01 | 0.809 | 0.209 | 1.41 | 0.507 | 478.5 | 30.2 | 166,491 |
| zerodce_noise_aware_n2nsel | Proposed, checkpoint by full val N2N loss (old rule: epoch 1) | 17.24 ± 3.71 | 0.554 ± 0.112 | 20.85 | 0.601 | 0.330 | 8.19 | 0.503 | 481.4 | 30.1 | 166,491 |
| zerodcepp_noise_aware | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) | 19.23 ± 5.01 | 0.767 ± 0.108 | 22.43 | 0.799 | 0.208 | 1.20 | 0.435 | 235.5 | 21.8 | 97,636 |
| sci | SCI (CVPR 2022), official medium.pt (trained mainly on LOL and LSRW) | 14.85 ± 4.43 | 0.524 ± 0.140 | 19.12 | 0.505 | 0.339 | 6.57 | 0.273 | 6.9 | 4.6 | 258 |
| ruas | RUAS (CVPR 2021), official lol.pt (3 IEM stages + NRM denoiser) | 16.45 ± 4.55 | 0.502 ± 0.117 | 18.66 | 0.521 | 0.270 | 6.54 | 0.371 | 106.5 | 14.3 | 3,438 |
| zerodce_last | Zero-DCE, last epoch (200) instead of best validation PSNR | 14.87 ± 3.11 | 0.504 ± 0.115 | 19.53 | 0.582 | 0.423 | 10.29 | 0.567 | 243.4 | 12.6 | 79,416 |
| zerodcepp_last_s4 | Zero-DCE++ (1/4), last epoch (200) | 14.13 ± 2.85 | 0.486 ± 0.118 | 17.67 | 0.560 | 0.434 | 10.92 | 0.556 | 14.5 | 5.8 | 10,561 |
| zerodce_last_noise_aware | Fully reference-free: Zero-DCE last epoch + gain denoiser (n2n_rec) | 15.84 ± 3.73 | 0.748 ± 0.100 | 21.08 | 0.806 | 0.229 | 1.65 | 0.567 | 477.4 | 30.0 | 166,491 |
| zerodcepp_last_noise_aware | Fully reference-free, fast: Zero-DCE++ (1/4) last epoch + gain denoiser | 15.18 ± 3.29 | 0.729 ± 0.106 | 19.14 | 0.787 | 0.238 | 1.88 | 0.556 | 236.2 | 21.6 | 97,636 |
