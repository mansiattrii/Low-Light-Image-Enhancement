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

## Results (run of 2026-12-01, RTX 3060 Laptop GPU)

What ran (details, timings and every decision in `docs/run_log.md`): E1, E2 and E3 completed
with the commands above and unchanged hyperparameters. **E4 did not complete**: it was stopped at
epoch 78 of 100 because the PC ran low on memory, so `weights/denoiser_pp.pth` does not exist and
`zerodcepp_noise_aware` is missing from `results/results.md`. E6 (H4) did not run because no
benchmark dataset is under `data/`. All numbers are on LOL eval15 (15 images) unless stated.

### The main finding: the reference-free checkpoint selection failed

For **all three** denoiser runs (E2, E3 and the partial E4), the lowest validation N2N loss came at
**epoch 1**, so the prescribed `denoiser.pth` files are almost untrained. On the E2 validation
split, epoch 1 has PSNR 16.44, SSIM 0.457 and output noise σ 10.5; epoch 100 has PSNR 17.29,
SSIM 0.732 and noise σ 2.5. Validation N2N was 0.0143 at epoch 1 and never fell below that
(0.0161 at epoch 100). The likely reason: `validate` computes the N2N loss with the final
γ = 2, and its regularization term is exactly zero for an identity mapping, so the criterion
rewards a denoiser that does little. A different reference-free criterion is needed. Candidates
to try are the reconstruction term alone, a fixed γ = 0, or simply the last epoch.

So that this does not hide what the method can do, I also evaluated each run's `last.pth`
(epoch 100; epoch 78 for E4) with `results/diagnostic_last_epoch/` (`make_config.py` regenerates
its config; nothing retrained). **This is a post-hoc diagnostic.** Taking the last epoch is
reference-free in itself, but I chose to look at it after seeing the selection fail. Treat it
as a result to confirm, not as the method's score.

| eval15 | PSNR | SSIM | GT-mean PSNR | LPIPS ↓ | Noise σ (refs 1.88) | GPU ms |
|---|---|---|---|---|---|---|
| zerodce | 16.88 | 0.525 | 20.47 | 0.389 | 9.88 | 11.1 |
| zerodce_bilateral | 17.82 | 0.745 | 21.81 | 0.334 | 0.58 | – |
| zerodce_n2n_nogain (prescribed, epoch 1) | 16.90 | 0.540 | 20.89 | 0.312 | 8.93 | 26.3 |
| zerodce_noise_aware (prescribed, epoch 1) | 17.24 | 0.554 | 20.85 | 0.330 | 8.19 | 26.2 |
| zerodce_n2n_nogain, epoch 100 (diagnostic) | 17.87 | 0.763 | 22.01 | 0.203 | 2.07 | 25.9 |
| zerodce_noise_aware, epoch 100 (diagnostic) | 17.91 | 0.765 | 22.03 | 0.196 | 2.16 | 26.2 |
| zerodcepp_s4 | 18.46 | 0.558 | 21.15 | 0.343 | 8.35 | 5.9 |
| zerodcepp_noise_aware, epoch 78 of an unfinished run (diagnostic) | 19.24 | 0.771 | 22.43 | 0.187 | 1.60 | 18.8 |

### H1: learned denoiser vs the tuned bilateral filter

**Not supported with the prescribed procedure.** The epoch-1 denoiser hardly denoises (noise σ
8.19 vs 9.88 for plain Zero-DCE). Against the bilateral filter it loses on PSNR (17.24 vs 17.82,
1 of 15 images better), SSIM (0.554 vs 0.745, 0 of 15) and GT-mean PSNR (20.85 vs 21.81).
LPIPS is a tie (0.330 vs 0.334, 9 of 15).

**Supported by the diagnostic, with caveats.** The epoch-100 denoiser matches the bilateral
filter on PSNR (17.91 vs 17.82: +0.09 dB on average, SD 0.18 across images, 9 of 15 better). It
is ahead on SSIM (0.765 vs 0.745, 12 of 15) and GT-mean PSNR (22.03 vs 21.81, 11 of 15). It is
clearly better on LPIPS (0.196 vs 0.334, better on **all 15** images). Its output noise σ of 2.16
is close to the references' 1.88, while the bilateral filter's 0.58 shows it over-smooths. That
is the texture-preservation claim of H1. The PSNR gap is well under the roughly 1 dB that 15
images can resolve, so "matches" is the right word, not "beats".

### H2: does the gain map help, most of all on the darkest images?

**Not supported.** With the prescribed epoch-1 models, the gain-conditioned version has higher
PSNR (17.24 vs 16.90; 12 of 15 images) and SSIM (15 of 15). But GT-mean PSNR is equal
(20.85 vs 20.89) and LPIPS is slightly worse (0.330 vs 0.312, 4 of 15). Most of the PSNR edge
comes from slightly different brightness and slightly lower noise after one epoch, not from
better denoising. Per image, sorted by input brightness, **the darkest images go the opposite
way to H2**. On the five darkest inputs (493, 778, 665, 23, 55; mean input brightness
0.026–0.036), gain minus no-gain is −0.13 dB PSNR, −0.17 dB GT-mean PSNR and +0.021 LPIPS (worse).
On the ten brighter ones it is +0.57 dB PSNR. 55.png, the image RESEARCH.md expected to benefit
most, is −0.45 dB.

The epoch-100 diagnostic says the same, at a smaller scale. The gain map adds +0.04 dB PSNR
(SD 0.06; 12 of 15 images) and −0.007 LPIPS (14 of 15), consistent but tiny. On the five darkest
images it is −0.01 dB PSNR and −0.03 dB GT-mean PSNR, against +0.07 / +0.04 dB on the rest. At
most, the gain map gives a negligible, fairly consistent gain, and none of it is concentrated on
dark images.

### H3: Zero-DCE++ speed and quality

**Speed: supported.** With curves estimated at 1/4 resolution (`zerodcepp_s4`, 10,561
parameters), Zero-DCE++ takes 11.8 ms per image on the CPU vs 194.8 ms for Zero-DCE (16.5× faster)
and 5.9 vs 11.1 ms on the GPU (1.9×). Without the downscaling it is *slower* than Zero-DCE on the
CPU (277.9 ms), so the speed comes from the 1/4 resolution, not from the depthwise convolutions.

**Quality: no loss on eval15; mixed overall.** On eval15, `zerodcepp_s4` scores better than
Zero-DCE: PSNR 18.46 vs 16.88 (11 of 15 images, but SD 3.0 dB across images), SSIM 0.558 vs 0.525,
LPIPS 0.343 vs 0.389 (15 of 15). Part of the PSNR gain is brightness: its output (0.434) is closer
to the references' 0.451 than Zero-DCE's (0.506). The GT-mean PSNR gap is smaller (21.15 vs 20.47).
On the validation split the order reverses (PSNR 15.53 vs 16.08; `results/val_results.md`), even
though that split chose its checkpoint. Also, the Zero-DCE++ checkpoint is from **epoch 5** of 200,
because validation PSNR peaked there while the zero-reference loss kept falling. "A small quality
loss" is not what we see; on these 15 images quality is similar or better. The fast pipeline with
the denoiser (`zerodcepp_noise_aware`) could not be evaluated as prescribed because E4 did not
finish. The diagnostic from its epoch-78 checkpoint (19.24 dB, LPIPS 0.187, 18.8 ms on the GPU)
suggests it would score best of all variants. It would also be faster than the Zero-DCE + denoiser
pipelines (26 ms on the GPU, about 380 ms on the CPU vs 185 ms), but that needs a completed run.

### H4

Not tested: no cross-dataset data was available.

### Comparison grid (`results/figures/comparison_grid.png`)

Rows are images 1, 111, 23 and 748; columns are all methods plus the reference.
- **Histogram equalization and CLAHE** brighten strongly but come out almost grey.
- **Zero-DCE variants** give natural brightness but a blue-green cast compared with the warmer
  references. It is most visible on 23.png, the darkest row, where every method is far from the
  warm reference (11.5–17 dB).
- **E=0.45** is visibly washed out and low-contrast.
- **Zero-DCE++** is slightly darker than Zero-DCE, closer to the reference brightness, and is the
  best PSNR column on 1.png and 748.png.
- **Bilateral** has the cleanest flat areas: at full size the wall and window in 748.png are
  smooth.
- **The two prescribed (epoch-1) N2N columns** look almost the same as plain Zero-DCE, coloured
  speckle included. This is the visual counterpart of their noise σ around 8–9.

At grid size, no difference between the gain and no-gain columns is visible. The grid does not
include the diagnostic epoch-100 models.

### Caveat

There are 15 test images, and paired per-image differences of a few tenths of a dB (H1 PSNR, all
of H2) are within the image-to-image spread. Only the LPIPS improvement of the epoch-100
denoiser over the bilateral filter (15 of 15 images) and the Zero-DCE++ speed-up are clear-cut.
The H1 support rests on a post-hoc checkpoint choice. Before claiming H1 in the report, it should
be confirmed with a reference-free selection rule fixed in advance (and E4 completed, E6 run).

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
