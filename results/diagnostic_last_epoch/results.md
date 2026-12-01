# Results on eval15 (test set)

- Images: 15 (first image 600x400)
- PSNR (dB) and SSIM on 8-bit RGB, data range [0, 1]; SSIM with an 11x11 Gaussian window (sigma 1.5), averaged over channels. Mean ± sample std over images.
- Brightness: mean output intensity in [0, 1]; the reference images average 0.451.
- GT-mean: PSNR/SSIM after scaling each output so its mean brightness matches the reference (removes the global brightness difference). LPIPS: AlexNet perceptual distance, lower is better (– when the lpips package is not installed).
- Noise σ: estimated noise in 8-bit levels from the finest Haar diagonal detail, no reference needed; the references average 1.88. Values far below the references mean lost texture.
- Time: wall-clock time of the enhancement call only (no file I/O), fastest of 3 runs per image after a warm-up call, averaged over images.
- Machine: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows, 8 PyTorch threads; GPU: NVIDIA GeForce RTX 3060 Laptop GPU. Python 3.11.9, PyTorch 2.14.1+cu130, OpenCV 5.0.0, scikit-image 0.26.0
- Generated: 2026-12-01 by `python -m src.evaluate`

| Method | Settings | PSNR (dB) ↑ | SSIM ↑ | GT-mean PSNR ↑ | GT-mean SSIM ↑ | LPIPS ↓ | Noise σ | Brightness | CPU ms / image | GPU ms / image | Learned params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| input (no enhancement) | - | 7.77 ± 2.62 | 0.195 ± 0.096 | 18.75 | 0.493 | 0.560 | 1.50 | 0.059 | 0.0 | – | 0 |
| gamma | gamma=0.25 | 16.87 ± 2.83 | 0.634 ± 0.103 | 19.55 | 0.647 | 0.414 | 4.51 | 0.437 | 7.4 | – | 0 |
| hist_eq | luma (YCrCb) | 14.24 ± 3.14 | 0.419 ± 0.101 | 17.23 | 0.478 | 0.592 | 11.50 | 0.512 | 4.4 | – | 0 |
| clahe | clip=32.0, tile=2 | 14.20 ± 1.77 | 0.392 ± 0.065 | 16.29 | 0.429 | 0.624 | 12.62 | 0.467 | 5.1 | – | 0 |
| zerodce | E=0.6, official-code loss formulas and weights | 16.88 ± 3.55 | 0.525 ± 0.112 | 20.47 | 0.576 | 0.389 | 9.88 | 0.506 | 188.9 | 11.0 | 79,416 |
| zerodce_bilateral | Zero-DCE, then bilateral filter (fixed-filter baseline) | 17.82 ± 4.06 | 0.745 ± 0.090 | 21.81 | 0.779 | 0.334 | 0.58 | 0.506 | 197.2 | – | 79,416 |
| zerodcepp_s4 | Zero-DCE++, curves estimated at 1/4 resolution | 18.46 ± 4.53 | 0.558 ± 0.117 | 21.15 | 0.581 | 0.343 | 8.35 | 0.434 | 12.2 | 7.8 | 10,561 |
| zerodce_n2n_nogain_last | Zero-DCE + N2N denoiser without gain map (ablation) [last.pth = epoch 100 of 100; diagnostic] | 17.87 ± 4.14 | 0.763 ± 0.092 | 22.01 | 0.807 | 0.203 | 2.07 | 0.506 | 384.7 | 25.9 | 165,195 |
| zerodce_noise_aware_last | Zero-DCE + gain-conditioned N2N denoiser (proposed) [last.pth = epoch 100 of 100; diagnostic] | 17.91 ± 4.16 | 0.765 ± 0.091 | 22.03 | 0.808 | 0.196 | 2.16 | 0.505 | 383.2 | 26.2 | 166,491 |
| zerodcepp_noise_aware_last | Zero-DCE++ (1/4) + gain-conditioned N2N denoiser (proposed, fast) [last.pth = epoch 78 of 100; diagnostic] | 19.24 ± 5.02 | 0.771 ± 0.106 | 22.43 | 0.804 | 0.187 | 1.60 | 0.434 | 184.7 | 18.8 | 97,636 |
