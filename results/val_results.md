# Results on the validation split

- Images: 35 (first image 600x400)
- PSNR (dB) and SSIM on 8-bit RGB, data range [0, 1]; SSIM with an 11x11 Gaussian window (sigma 1.5), averaged over channels. Mean ± sample std over images.
- Brightness: mean output intensity in [0, 1]; the reference images average 0.458.
- GT-mean: PSNR/SSIM after scaling each output so its mean brightness matches the reference (removes the global brightness difference). LPIPS: AlexNet perceptual distance, lower is better (– when the lpips package is not installed).
- Noise σ: estimated noise in 8-bit levels from the finest Haar diagonal detail, no reference needed; the references average 1.42. Values far below the references mean lost texture.
- Time: wall-clock time of the enhancement call only (no file I/O), fastest of 3 runs per image after a warm-up call, averaged over images.
- Machine: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows, 8 PyTorch threads; GPU: NVIDIA GeForce RTX 3060 Laptop GPU. Python 3.11.9, PyTorch 2.14.1+cu130, OpenCV 5.0.0, scikit-image 0.26.0
- Generated: 2026-12-02 by `python -m src.evaluate`

| Method | Settings | PSNR (dB) ↑ | SSIM ↑ | GT-mean PSNR ↑ | GT-mean SSIM ↑ | LPIPS ↓ | Noise σ | Brightness | CPU ms / image | GPU ms / image | Learned params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| input (no enhancement) | - | 7.22 ± 1.96 | 0.134 ± 0.093 | 16.75 | 0.376 | 0.645 | 1.48 | 0.044 | 0.0 | – | 0 |
| gamma | gamma=0.25 | 16.39 ± 3.45 | 0.552 ± 0.149 | 18.94 | 0.536 | 0.540 | 6.07 | 0.391 | 7.8 | – | 0 |
| hist_eq | luma (YCrCb) | 15.28 ± 2.24 | 0.388 ± 0.135 | 18.23 | 0.431 | 0.651 | 14.90 | 0.506 | 5.1 | – | 0 |
| clahe | clip=32.0, tile=2 | 15.50 ± 2.32 | 0.386 ± 0.097 | 17.49 | 0.397 | 0.668 | 14.43 | 0.433 | 5.7 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 16.08 ± 3.85 | 0.427 ± 0.154 | 18.67 | 0.437 | 0.543 | 13.13 | 0.433 | 244.9 | 12.4 | 79,416 |
| zerodce_paper | E=0.6, paper loss equations and weights | 15.49 ± 4.43 | 0.441 ± 0.157 | 18.51 | 0.445 | 0.523 | 11.09 | 0.403 | 247.3 | 12.5 | 79,416 |
| zerodce_paper_e045 | E=0.45, paper loss equations (ablation: mean brightness of training references) | 14.65 ± 2.44 | 0.380 ± 0.149 | 15.48 | 0.357 | 0.628 | 14.33 | 0.382 | 247.3 | 12.6 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 17.36 ± 4.71 | 0.733 ± 0.096 | 21.02 | 0.752 | 0.399 | 0.76 | 0.433 | 252.1 | – | 79,416 |
| zerodcepp | Zero-DCE++, full-resolution curves | 15.66 ± 5.03 | 0.449 ± 0.164 | 18.74 | 0.438 | 0.498 | 9.92 | 0.355 | 381.1 | 12.3 | 10,561 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 15.53 ± 4.92 | 0.447 ± 0.163 | 18.57 | 0.435 | 0.499 | 9.86 | 0.351 | 12.9 | 5.6 | 10,561 |
| zerodce_n2n_nogain | Zero-DCE + N2N denoiser without gain map (ablation) | 17.34 ± 4.66 | 0.738 ± 0.102 | 21.02 | 0.751 | 0.284 | 1.79 | 0.434 | 503.3 | 30.9 | 165,195 |
| zerodce_noise_aware | Zero-DCE + gain-conditioned N2N denoiser (proposed) | 17.34 ± 4.66 | 0.742 ± 0.101 | 21.05 | 0.757 | 0.280 | 1.68 | 0.434 | 494.7 | 30.8 | 166,491 |
| zerodce_noise_aware_n2nsel | Proposed, checkpoint by full val N2N loss (old rule: epoch 1) | 16.45 ± 4.11 | 0.458 ± 0.153 | 19.21 | 0.463 | 0.473 | 10.57 | 0.430 | 489.9 | 28.4 | 166,491 |
| zerodcepp_noise_aware | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) | 16.17 ± 5.46 | 0.690 ± 0.145 | 20.17 | 0.729 | 0.293 | 1.35 | 0.352 | 237.3 | 19.9 | 97,636 |
| sci | SCI (CVPR 2022), official medium.pt (trained mainly on LOL and LSRW) | 12.34 ± 4.90 | 0.396 ± 0.185 | 17.36 | 0.383 | 0.493 | 6.76 | 0.210 | 6.0 | 2.4 | 258 |
| ruas | RUAS (CVPR 2021), official lol.pt (3 IEM stages + NRM denoiser) | 12.87 ± 4.15 | 0.401 ± 0.145 | 16.74 | 0.408 | 0.396 | 6.33 | 0.282 | 100.0 | 13.8 | 3,438 |
| zerodce_last | Zero-DCE, last epoch (200) instead of best validation PSNR | 15.22 ± 3.01 | 0.412 ± 0.151 | 18.41 | 0.446 | 0.574 | 14.62 | 0.499 | 238.0 | 11.5 | 79,416 |
| zerodcepp_last_s4 | Zero-DCE++ (1/4), last epoch (200) | 14.14 ± 1.81 | 0.394 ± 0.157 | 16.76 | 0.438 | 0.597 | 16.31 | 0.526 | 12.3 | 3.7 | 10,561 |
| zerodce_last_noise_aware | Fully reference-free: Zero-DCE last epoch + gain denoiser (n2n_rec) | 16.75 ± 3.88 | 0.753 ± 0.084 | 21.00 | 0.778 | 0.281 | 2.02 | 0.499 | 463.6 | 27.5 | 166,491 |
| zerodcepp_last_noise_aware | Fully reference-free, fast: Zero-DCE++ (1/4) last epoch + gain denoiser | 15.95 ± 2.68 | 0.731 ± 0.075 | 19.11 | 0.765 | 0.291 | 2.43 | 0.526 | 240.7 | 20.9 | 97,636 |
