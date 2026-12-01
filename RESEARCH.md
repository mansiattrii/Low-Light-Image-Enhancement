# Mini project: Noise-Aware Zero-Reference Low-Light Enhancement

This extends the base project (README.md) into a research mini project. The base project found
that Zero-DCE multiplies sensor noise by about five (estimated noise 9.9 vs 1.9 in the
references) and that the best fix available was a hand-tuned bilateral filter, which scores
well but blurs fine texture. This project asks whether a learned denoiser that knows *where*
the curve amplified noise can do better, while keeping the whole pipeline free of reference
images.

## Research question and hypotheses

**Question.** Can low-light enhancement and denoising both be learned without any
normal-light reference image, and does telling the denoiser how much each pixel was
amplified help?

- **H1.** A self-supervised (Neighbor2Neighbor) denoiser after Zero-DCE matches or beats the
  tuned bilateral filter on PSNR/SSIM, and keeps more texture (output noise closer to the
  references', better LPIPS).
- **H2.** Conditioning the denoiser on the curve's per-pixel gain improves on the same
  denoiser without it (ablation), most of all on the darkest images.
- **H3.** Zero-DCE++ (10,561 parameters, curves estimated at reduced resolution) is several
  times faster than Zero-DCE with a small quality loss, so the full pipeline can stay fast.
- **H4.** The conclusions hold on datasets nothing was tuned on (LOL-v2, DICM, LIME, MEF,
  NPE).

## Method

1. **Curve network (unchanged, trained with zero-reference losses).** Zero-DCE, or Zero-DCE++
   (`zerodce.arch: dce++`): depthwise separable convolutions, one curve map shared by all 8
   iterations, estimated on an input downscaled by `scale_factor`.
2. **Gain map (new, no parameters).** The curve `LE(x) = x + αx(1 − x)` is applied 8 times.
   By the chain rule its slope at each pixel is the product of `1 + α_k(1 − 2x_k)` over the
   iterations (`src/zerodce.py: curve_gain`, checked against autograd in the tests). Input
   noise is multiplied by this slope, so it is an exact, free map of noise amplification: up
   to 256× for black pixels, about 1× where the image was already bright.
3. **Gain-conditioned denoiser (new, 87k parameters).** A residual CNN with dilated
   convolutions takes the enhanced image plus the log gain map and predicts the noise to
   subtract (`src/noise_aware.py: GainDenoiser`).
4. **Self-supervised training.** The curve network is frozen. The denoiser is trained with
   the Neighbor2Neighbor loss (Huang et al., CVPR 2021) on the enhanced crops: two
   half-resolution images are sampled from neighbouring pixels, which show the same scene with
   independent noise, and the network learns to predict one from the other. **No reference is
   used for training, and by default none for choosing the checkpoint either** (lowest
   validation N2N loss). This removes a limitation of the base project, which picked
   Zero-DCE's epoch by validation PSNR.

## What is implemented

| Piece | Where | Tested |
|---|---|---|
| Zero-DCE++ backbone (10,561 params, as in the official code) | `src/zerodce.py` | shapes, parameter count, training run |
| Exact curve gain map | `src/zerodce.py: curve_gain` | matches autograd |
| Gain-conditioned denoiser, Neighbor2Neighbor sampling and loss | `src/noise_aware.py` | neighbour sampling, denoises synthetic noise |
| Denoiser training with resume and reference-free checkpoint selection | `src/train_denoiser.py` | tiny run and resume, with and without gain |
| GT-mean PSNR/SSIM, LPIPS (optional), noise σ in every table | `src/metrics.py`, `src/evaluate.py` | yes |
| Cross-dataset evaluation: paired (LOL-v2) and unpaired (DICM, LIME, MEF, NPE, with NIQE) | `src/benchmark.py` | unpaired run |
| All new models as evaluation variants (skipped until trained) | `config.yaml: evaluation.zerodce_variants` | – |

## Preliminary check (one image, CPU)

`python scripts/preliminary_single_image.py` trains each denoiser for 600 steps on crops of
the bundled sample image only, which is possible because the training needs no clean image.
Estimated output noise (8-bit levels; LOL references average about 1.9):

| Output | Noise σ |
|---|---|
| Zero-DCE | 5.50 |
| Zero-DCE + bilateral (tuned for PSNR) | 0.28 |
| Zero-DCE + N2N denoiser, no gain | 2.49 |
| Zero-DCE + N2N denoiser, gain-conditioned | 2.65 |

![Zoomed crop: Zero-DCE, bilateral, N2N without and with gain](results/noise_aware/preliminary_single_image_crop.png)

The learned denoisers keep edges (plate rims, reflections) that the bilateral filter blurs,
and land near the references' noise level instead of far below it. Some low-frequency colour
noise remains in flat areas, and with this little training the gain map makes no visible
difference. That is what the full experiments have to settle (H2).

## Running the experiments (on the RTX 3060 PC)

Setup once, in the project's virtual environment (with CUDA PyTorch already installed):

```powershell
pip install -r requirements-research.txt
```

The base project's Zero-DCE took about 10 s per epoch on the RTX 3060, so each run below takes
roughly 0.5 to 1.5 hours. Every run resumes from `last.pth` if interrupted.

**E1. Zero-DCE++** (H3):

```powershell
python -m src.train --arch dce++ --output-dir checkpoints/zerodcepp
copy checkpoints\zerodcepp\zerodce.pth weights\zerodcepp.pth
```

**E2. Proposed: gain-conditioned denoiser on Zero-DCE** (H1):

```powershell
python -m src.train_denoiser --output-dir checkpoints/noise_aware
copy checkpoints\noise_aware\denoiser.pth weights\denoiser.pth
```

**E3. Ablation: same denoiser without the gain map** (H2):

```powershell
python -m src.train_denoiser --no-gain --output-dir checkpoints/noise_aware_nogain
copy checkpoints\noise_aware_nogain\denoiser.pth weights\denoiser_nogain.pth
```

**E4. Fast pipeline: denoiser on Zero-DCE++** (H3, after E1):

```powershell
python -m src.train_denoiser --enhancer-weights weights/zerodcepp.pth --enhancer-arch dce++ --enhancer-scale-factor 4 --output-dir checkpoints/noise_aware_pp
copy checkpoints\noise_aware_pp\denoiser.pth weights\denoiser_pp.pth
```

**E5. Evaluation on LOL eval15** (all trained variants appear automatically):

```powershell
python -m src.evaluate
python -m src.figures
```

**E6. Cross-dataset** (H4). Put the datasets where `benchmark.datasets` in `config.yaml`
expects them (`data/LOL-v2/Real_captured/Test/{Low,Normal}`, `data/unpaired/DICM`, ...).
LOL-v2 is distributed by its authors (Yang et al., "Sparse Gradient Regularized Deep Retinex
Network", TIP 2021); DICM, LIME, MEF and NPE are redistributed by many low-light enhancement
repositories. Missing datasets are skipped.

```powershell
python -m src.benchmark
```

**Optional E7.** Checkpoint selection by validation PSNR instead of the reference-free N2N
loss (`--select-by psnr`), to measure what the reference-free choice costs.

## What to look at in the results

- `results/results.md`: PSNR/SSIM, GT-mean PSNR/SSIM (removes the brightness mismatch
  that zero-reference methods cannot avoid), LPIPS, noise σ and timing, for every method.
- E2 vs `zerodce_bilateral`: H1. Better LPIPS and noise σ near the references' 1.9 with
  similar PSNR would support it even if PSNR is slightly lower, since the base project showed
  PSNR rewards blur.
- E2 vs E3: H2. Compare per image in `results_per_image.csv` as well; the gain map should
  matter most on the darkest inputs (e.g. 55.png).
- `zerodcepp_s4` and `zerodcepp_noise_aware` timing vs `zerodce`: H3.
- `results/benchmark/`: H4.

## Threats to validity (for the report)

- **Neighbor2Neighbor assumes pixel-independent, zero-mean noise.** Real camera noise is
  partly correlated by demosaicing and processing, which may be why some low-frequency
  colour noise survives. A wider sampling stride or a pixel-shuffle downsampling step
  (as in AP-BSN) are possible fixes.
- **Small test set** (15 images in eval15): differences under about 1 dB are within the
  image-to-image spread, which is why LOL-v2 (100 pairs) is included.
- **Noise σ cannot tell noise from texture**, so it is read together with LPIPS and the
  zoomed figures.

## Related work to cite and position against

- Zero-DCE (Guo et al., CVPR 2020) and Zero-DCE++ (Li et al., TPAMI 2021): the curve model.
- Neighbor2Neighbor (Huang et al., CVPR 2021), Noise2Void (Krull et al., CVPR 2019): the
  self-supervised denoising this builds on.
- RUAS (Liu et al., CVPR 2021), SCI (Ma et al., CVPR 2022), Zero-IG (Shi et al., CVPR 2024),
  EnlightenGAN (Jiang et al., TIP 2021): other enhancement methods trained without paired
  references, some with built-in denoising; the natural comparisons for the report.
- LOL (Wei et al., BMVC 2018), LOL-v2 (Yang et al., TIP 2021), LPIPS (Zhang et al., CVPR
  2018), NIQE (Mittal et al., 2013): data and metrics.

Check each reference against the paper itself before citing it in the report.
