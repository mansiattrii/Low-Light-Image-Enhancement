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
   used for training, and by default none for choosing the checkpoint either**: the epoch
   with the lowest validation N2N *reconstruction term* ‖f(g₁(y)) − g₂(y)‖² is kept
   (`select_by: n2n_rec`). This removes a limitation of the base project, which picked
   Zero-DCE's epoch by validation PSNR. The first version used the full N2N loss with the final
   γ = 2 (`select_by: n2n`). Its regularization term is zero for an identity mapping, and the
   denoiser starts as one, so it chose epoch 1 in every run (see Results).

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

The committed denoisers were trained with the reconstruction-term selection (`select_by:
n2n_rec`, the default since 2026-12-02) into `checkpoints/*_rec`. Use
`powershell -ExecutionPolicy Bypass -File scripts\run_rec_selection.ps1`, which runs E2–E4 with
those output directories, copies the weights, and can be rerun to resume. The first runs,
selected by the full N2N loss, are kept as `weights/denoiser*_n2nsel.pth`.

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

**Optional E7.** Checkpoint selection by validation PSNR instead of the reference-free
reconstruction term (`--select-by psnr`), to measure what the reference-free choice costs.
(Not run. The retrained runs' validation PSNR at the selected epoch is within 0.03 dB of the
run's best, so the expected cost is small.)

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

## Results (runs of 2026-12-01/02, RTX 3060 Laptop GPU)

All of E1–E6 ran with the hyperparameters in `config.yaml` (E6 on LOL-v2 only; the unpaired sets
were not downloaded). `docs/run_log.md` has the timings, logs and every decision. Unless stated,
numbers are on LOL eval15 (15 images); the references average output noise σ 1.88.

### Checkpoint selection: the first rule failed, and was replaced

The first runs selected each denoiser checkpoint by the full validation N2N loss (with the final
γ = 2). This chose **epoch 1** for E2, E3 and E4, giving barely trained denoisers. On eval15 the
proposed model selected this way scores 17.24 dB / SSIM 0.554 / noise σ 8.19 (row
`zerodce_noise_aware_n2nsel`), against 9.88 for no denoising at all. The cause: the denoiser
starts as an exact identity mapping, and for an identity mapping the regularization term is
zero, so early epochs score best.

The rule is now the **validation reconstruction term alone** (`select_by: n2n_rec`). It is still
reference-free, it is a held-out estimate of the Noise2Noise-type objective, and I fixed it
before retraining. The three denoisers were retrained with identical settings. The new rule
chose **epochs 30 (E2), 37 (E3) and 24 (E4)**. In all three, validation PSNR at that epoch is
within 0.03 dB of its best over the run, and validation noise σ is 1.35–1.80. One caveat: the
rule was *changed* after seeing the old one fail, although the new one never looks at a
reference image. An earlier diagnostic using each run's last epoch
(`results/diagnostic_last_epoch/`) gives nearly the same numbers, so the conclusions don't
depend on the exact epoch.

| eval15 | PSNR | SSIM | GT-mean PSNR | LPIPS ↓ | Noise σ | CPU ms | GPU ms |
|---|---|---|---|---|---|---|---|
| zerodce | 16.88 | 0.525 | 20.47 | 0.389 | 9.88 | 285.5 | 15.4 |
| zerodce_bilateral | 17.82 | 0.745 | 21.81 | 0.334 | 0.58 | 275.1 | – |
| zerodce_n2n_nogain (E3) | 17.89 | 0.764 | 22.04 | 0.209 | 1.48 | 527.1 | 29.5 |
| **zerodce_noise_aware (E2, proposed)** | 17.86 | 0.767 | 22.01 | 0.209 | 1.41 | 437.5 | 30.5 |
| zerodce_noise_aware_n2nsel (old rule, epoch 1) | 17.24 | 0.554 | 20.85 | 0.330 | 8.19 | 428.4 | 29.5 |
| zerodcepp_s4 (E1) | 18.46 | 0.558 | 21.15 | 0.343 | 8.35 | 17.5 | 5.5 |
| **zerodcepp_noise_aware (E4, proposed fast)** | 19.23 | 0.767 | 22.43 | 0.208 | 1.20 | 242.1 | 25.9 |

CPU timings in this run are about 1.45× slower across the board than the first evaluation
(Zero-DCE: 285 vs 195 ms), apparently because the PC was busier, so only ratios within a run
are compared.

### H1: learned denoiser vs the tuned bilateral filter — supported

On eval15 the proposed pipeline equals the bilateral filter on PSNR: 17.86 vs 17.82 dB, a paired
difference of +0.04 dB (SD 0.17), better on 7 of 15 images. It is better on the other metrics:
- SSIM: 0.767 vs 0.745 (13 of 15 images).
- GT-mean PSNR: 22.01 vs 21.81 (11 of 15).
- LPIPS: 0.209 vs 0.334, better on **all 15 images**.

It keeps texture: output noise σ is 1.41, close to the references' 1.88, while the bilateral
filter's 0.58 shows over-smoothing.

The cross-dataset sets (E6, 100 images each, nothing tuned on them) agree:

| | Real_captured: denoiser vs bilateral | Synthetic: denoiser vs bilateral |
|---|---|---|
| PSNR | 15.83 vs 15.88 dB (better on 23/100) | 15.38 vs 15.31 dB (64/100) |
| GT-mean PSNR | 22.38 vs 22.13 (65/100) | 20.69 vs 20.29 (98/100) |
| LPIPS | 0.243 vs 0.414 (**100/100**) | 0.263 vs 0.400 (**100/100**) |

In short, the PSNR is the same, and the perceptual and structural quality is clearly better.

One limit: LOL-v2 Synthetic has little noise (Zero-DCE's output σ is 2.51, the references'
2.48). There, any denoising hurts LPIPS compared with no denoising: 0.263 for the denoiser
(worse on 94 of 100 images) and 0.400 for the bilateral filter, against 0.220 for plain
Zero-DCE. The learned denoiser removes some real texture when there is little noise to remove;
the bilateral filter removes much more.

### H2: does the gain map help, most of all on the darkest images? — not supported

The gain map makes no useful difference, and where there is a consistent sign it is slightly
negative:

| Gain minus no gain | PSNR | Gain better on | LPIPS |
|---|---|---|---|
| eval15, all 15 | −0.02 dB (SD 0.02) | 2/15 | −0.001 (better on 11/15) |
| eval15, 5 darkest (493, 778, 665, 23, 55) | −0.015 dB | 1/5 | +0.003 |
| LOL-v2 Real, all 100 | −0.02 dB | 15/100 | +0.001 |
| LOL-v2 Real, 20 darkest (input brightness 0.014–0.030) | −0.045 dB | 5/20 | ±0.000 |
| LOL-v2 Synthetic, all 100 | −0.03 dB | 5/100 | +0.004 |

All of these are hundredths of a dB, far below what anyone could see. Also on eval15, SSIM is
+0.003 (gain better on 14/15), noise σ 1.41 vs 1.48, and GT-mean PSNR −0.03 dB. The darkest
images, where the gain map varies most, show no extra benefit; on LOL-v2 Real the small
difference is in fact largest there.

A possible explanation, not tested: a CNN can estimate noise strength from the enhanced image
itself (noise is visible where the image is flat), so the gain map adds little information.
The base project's first explanation, that pixels were amplified by different amounts, is
true. But that amplification seems to be recoverable without being told.

### H3: Zero-DCE++ is faster with no quality loss — speed supported, quality better than expected

- **Speed.** At 1/4 resolution (`zerodcepp_s4`, 10,561 parameters), the curve network takes
  17.5 vs 285.5 ms on the CPU (16×; 16.5× in the first run) and 5.5 vs 15.4 ms on the GPU
  (1.9–2.8× across the two runs). At full resolution it is *slower* than Zero-DCE on the CPU
  (411 ms), so the speed comes from the 1/4-resolution curves.
- **Quality.** Equal or better than Zero-DCE: eval15 18.46 vs 16.88 dB, LPIPS 0.343 vs 0.389
  (better on 15/15). LOL-v2 Real 16.34 vs 14.80 dB (72/100), LPIPS 0.363 vs 0.427 (99/100).
  LOL-v2 Synthetic is level: 15.34 vs 15.31 dB, LPIPS 0.227 vs 0.220. Part of the gain is
  brightness: Zero-DCE++ outputs are darker and closer to the references. Two caveats: it was
  lower on the LOL validation split (15.53 vs 16.08 dB), and its checkpoint is from epoch 5
  of 200 (best validation PSNR).
- **Full fast pipeline.** Zero-DCE++ + denoiser (E4) is the best variant on eval15 (19.23 dB,
  LPIPS 0.208) and on LOL-v2 Real (17.02 dB, LPIPS 0.240). It is faster than the Zero-DCE
  pipeline: 242 vs 438 ms on the CPU, 25.9 vs 30.5 ms on the GPU. The denoiser itself now
  dominates the run time. On LOL-v2 Synthetic it is slightly worse than the Zero-DCE pipeline
  (LPIPS 0.284 vs 0.263).

### H4: do the conclusions hold on data nothing was tuned on? — supported on LOL-v2

Both LOL-v2 test sets (`results/benchmark/`) give the same verdicts as eval15:
- H1 holds on both (same PSNR as the bilateral filter, LPIPS better on 100/100 images).
- H2's null result holds on both.
- H3 holds on Real and is neutral on Synthetic.

The unpaired sets (DICM, LIME, MEF, NPE) were not tested.

### Comparison grid (`results/figures/comparison_grid.png`)

Rows are images 1, 111, 23 and 748; columns are every method plus the reference.
- **Histogram equalization and CLAHE** brighten strongly but come out almost grey.
- **The Zero-DCE variants** have a blue-green cast compared with the warmer references. It is
  clearest on 23.png, the darkest row, where every method is far from the warm reference
  (11.5–17 dB).
- **E=0.45** is visibly washed out.

Zoomed in on the tiled wall of 748.png:
- **Plain Zero-DCE and the old-rule denoiser** (`_n2nsel`) show coloured speckle.
- **The bilateral filter** removes it, but flattens the tile lines too.
- **The new gain and no-gain denoisers** are clean and keep the tile lines and the plant's
  leaves.
- **Zero-DCE++ + denoiser** is equally clean and slightly darker, closer to the reference.

At grid size, the gain and no-gain columns cannot be told apart, which fits H2. The
Zero-DCE++ + denoiser column has the highest PSNR/SSIM on three of the four rows (1, 111, 748).

### Caveats

- eval15 has 15 images, so differences of a few tenths of a dB are within the image-to-image
  spread. The LOL-v2 sets (100 images each) are why per-image win counts are reported.
- The clear-cut results are:
  - LPIPS of the learned denoiser vs the bilateral filter (better on every image of all three
    test sets);
  - the selection-rule failure;
  - the Zero-DCE++ speed-up;
  - the absence of any gain-map benefit (H2).
- The new selection rule was chosen after the old one failed (see above).
- Zero-DCE++ uses an epoch-5 checkpoint, picked by validation PSNR as in the base project.
- Unpaired cross-dataset tests are still open.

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
