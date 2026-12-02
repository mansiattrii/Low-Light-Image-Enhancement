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
| SCI and RUAS inference networks for the official weights (`baseline:` variants) | `src/baselines.py`, `scripts/fetch_baselines.py` | checkpoint layouts, loading, evaluation path; matches official code exactly (checked once) |
| Paired Wilcoxon signed-rank tests with Holm correction | `src/stats.py` → `results/significance.md` | Holm, wins, ties, image alignment |
| LOL-v2 / LOL-v1 overlap check | `scripts/check_overlap.py` | – |

**Additional runs (2026-12-02):**

```powershell
python scripts/fetch_baselines.py          # SCI and RUAS checkpoints -> data/baselines/
powershell -ExecutionPolicy Bypass -File scripts\run_reference_free.ps1   # last-epoch curves + denoisers
python -m src.evaluate; python -m src.benchmark --datasets lolv2_real lolv2_synthetic
python -m src.stats                         # -> results/significance.md
python scripts/check_overlap.py             # LOL-v2 vs LOL-v1 duplicates
```

`weights/zerodce_last.pth` and `weights/zerodcepp_last.pth` are the epoch-200 models from
`checkpoints/zerodce_official/last.pth` and `checkpoints/zerodcepp/last.pth`.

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

All of E1–E6 ran with the hyperparameters in `config.yaml`. Added on 2026-12-02:
- two published zero-reference baselines (SCI, RUAS);
- a fully reference-free variant of the pipeline;
- paired significance tests (`results/significance.md`).

`docs/run_log.md` has timings, logs and decisions. Unless stated, numbers are on LOL eval15 (15
images); the references average output noise σ 1.88 and brightness 0.451.

**Test sets.**
- **LOL eval15** (15 images): the main test set.
- **LOL-v2 Synthetic test** (100 pairs): independent of LOL. No input or scene is shared
  (`scripts/check_overlap.py`). This is the only true cross-dataset test.
- **LOL-v2 Real_captured test** (100 pairs): **not independent.** 89 of its 100 low-light inputs
  are pixel-identical to LOL-v1 images: 83 are in our training split, 3 in our validation split
  and 3 in eval15. Every learned method here saw them during unsupervised training, including
  the SCI and RUAS weights, which were also trained on LOL. I report it as an in-distribution
  set; `results/benchmark/README.md` explains this. An earlier version of this section treated
  it as cross-dataset, which was wrong.

**Statistics.** Each comparison uses a two-sided Wilcoxon signed-rank test on per-image
differences, with Holm correction over the 44 tests of each dataset. The comparisons were fixed
in `src/stats.py` before running. "Significant" below means Holm-adjusted p < 0.05.

### Checkpoint selection: the first rule failed, and was replaced

The first runs selected each denoiser checkpoint by the full validation N2N loss (with the final
γ = 2). This chose **epoch 1** for E2, E3 and E4. The denoiser starts as an exact identity
mapping, and for an identity mapping the loss's regularization term is zero, so early epochs
always scored best.

The rule is now the **validation reconstruction term alone** (`select_by: n2n_rec`). It is still
reference-free, and I fixed it before retraining. It chose epochs 30, 37 and 24, and validation
PSNR at those epochs is within 0.03 dB of each run's best. On eval15, new vs old rule improves
all four metrics significantly: +0.63 dB PSNR, +0.21 SSIM, +1.17 dB GT-mean PSNR, −0.12 LPIPS,
better on 14–15 of 15 images. Caveat: the rule was changed after seeing the old one fail.

### Main results (eval15)

| Method | PSNR | SSIM | GT-mean PSNR | LPIPS ↓ | Noise σ | Brightness | GPU ms | Params |
|---|---|---|---|---|---|---|---|---|
| Zero-DCE | 16.88 | 0.525 | 20.47 | 0.389 | 9.88 | 0.506 | 12.7 | 79,416 |
| Zero-DCE + bilateral | 17.82 | 0.745 | 21.81 | 0.334 | 0.58 | 0.506 | – | 79,416 |
| SCI (CVPR 2022, official weights) | 14.85 | 0.524 | 19.12 | 0.339 | 6.57 | 0.273 | 4.6 | 258 |
| RUAS (CVPR 2021, official weights) | 16.45 | 0.502 | 18.66 | 0.270 | 6.54 | 0.371 | 14.3 | 3,438 |
| **Proposed**: Zero-DCE + gain denoiser | 17.86 | 0.767 | 22.01 | 0.209 | 1.41 | 0.507 | 30.2 | 166,491 |
| Same, no gain map (E3) | 17.89 | 0.764 | 22.04 | 0.209 | 1.48 | 0.507 | 29.9 | 165,195 |
| Same, old selection rule (epoch 1) | 17.24 | 0.554 | 20.85 | 0.330 | 8.19 | 0.503 | – | 166,491 |
| Zero-DCE++ (1/4 resolution) | 18.46 | 0.558 | 21.15 | 0.343 | 8.35 | 0.434 | 6.4 | 10,561 |
| **Proposed fast**: Zero-DCE++ + gain denoiser | 19.23 | 0.767 | 22.43 | 0.208 | 1.20 | 0.435 | 21.8 | 97,636 |
| Fully reference-free proposed | 15.84 | 0.748 | 21.08 | 0.229 | 1.65 | 0.567 | 30.0 | 166,491 |
| Fully reference-free proposed fast | 15.18 | 0.729 | 19.14 | 0.238 | 1.88 | 0.556 | 21.6 | 97,636 |

GPU times are from one run and vary by ±30% between runs. CPU times are in
`results/results.md`; on the CPU, Zero-DCE++ at 1/4 resolution is about 16× faster than
Zero-DCE in every run.

### Comparison with published zero-reference methods (SCI, RUAS)

**Setup.** `src/baselines.py` re-implements the inference networks of SCI and RUAS. On a LOL
image it reproduces the official code's output exactly (maximum difference 0.0). The official
checkpoints are downloaded by `scripts/fetch_baselines.py` from pinned commits, checked by
SHA-256, and not redistributed. Their released weights come from these repositories' own
training: SCI `medium.pt` mainly on LOL and LSRW, RUAS `lol.pt` on LOL. Neither repository says
which LOL images were used, so they may include the eval15 inputs (without references).

**eval15.** The proposed pipeline has better SSIM and LPIPS than both. Against SCI both
differences are significant (+0.243 SSIM, −0.130 LPIPS); against RUAS only SSIM is (+0.266,
15/15 images; LPIPS −0.061 is not after correction). PSNR differences are not significant: SCI
and RUAS are much darker (brightness 0.27 and 0.37), which costs them on some images and not
others. The fast pipeline is significantly better than RUAS on SSIM, GT-mean PSNR and LPIPS,
and than SCI on SSIM and LPIPS.

**LOL-v2 Synthetic (independent):**
- **RUAS**: the proposed pipeline is significantly better on all four metrics (PSNR +1.97 dB,
  SSIM +0.138, GT-mean +2.82 dB, LPIPS −0.101).
- **SCI is the strongest competitor here.**
  - The proposed pipeline is significantly better on GT-mean PSNR (+1.96 dB), but
    **significantly worse on LPIPS** (0.263 vs 0.233, +0.030; better on only 35/100 images).
  - PSNR and SSIM do not differ significantly.
  - This set has little noise, and denoising costs texture. Plain Zero-DCE scores LPIPS 0.220,
    better than both.

**LOL-v2 Real (in-distribution).** The proposed pipeline is significantly better than SCI and
RUAS on SSIM, GT-mean PSNR and LPIPS. SCI's PSNR (17.36 dB) is the highest of all methods there;
its dark output happens to suit this set's darker references (0.369 vs 0.451 on eval15).

**Overall:** on noisy real photos (eval15, LOL-v2 Real) the proposed pipeline beats both
published methods on structural and perceptual quality. On clean synthetic images SCI is
perceptually better.

### H1: learned denoiser vs the tuned bilateral filter — supported

| Proposed vs bilateral | PSNR | SSIM | GT-mean PSNR | LPIPS |
|---|---|---|---|---|
| eval15 | +0.04 dB (n.s.) | **+0.023** (13/15) | +0.20 dB (n.s., p 0.015 before correction) | **−0.126** (15/15) |
| LOL-v2 Synthetic (independent) | **+0.07 dB** | **+0.085** (99/100) | **+0.41 dB** (98/100) | **−0.137** (100/100) |
| LOL-v2 Real (in-distribution) | **−0.05 dB** (23/100) | **+0.026** | **+0.25 dB** | **−0.171** (100/100) |

Bold = significant after Holm correction. The PSNR is practically the same, within ±0.07 dB.
SSIM and LPIPS are significantly better on all three test sets, and LPIPS is better on 215 of
215 images. Output noise σ (eval15) is 1.41 against the references' 1.88; the bilateral filter's
0.58 means over-smoothing. The bilateral filter's PSNR on these sets is no different, but it
removes texture the learned denoiser keeps.

### H2: does the gain map help, most of all on the darkest images? — not supported

Gain minus no-gain PSNR is −0.02 dB on eval15, −0.02 dB on LOL-v2 Real and −0.03 dB on LOL-v2
Synthetic. These **small PSNR losses are statistically significant**: on eval15 (gain better on 2/15
images), and on PSNR and GT-mean PSNR on both LOL-v2 sets. The exception is SSIM, which favours
the gain map slightly on eval15 (+0.003, not significant) and on LOL-v2 Real (+0.002,
significant). On LOL-v2 Synthetic all four metrics are significantly, but negligibly, worse with
it. On the darkest images it is no better: −0.015 dB on eval15's darkest 5, −0.045 dB on LOL-v2
Real's darkest 20.

So the gain map gives a consistent but negligible PSNR *loss*, a few hundredths of a dB. That rejects
H2: it does not help, and it gives nothing extra where the curve amplified noise most. A
possible explanation, not tested: the denoiser can read the noise level off the enhanced image
itself, so the gain map adds no information.

### H3: Zero-DCE++ speed and quality — speed supported; quality equal or better

- **Speed.** At 1/4 resolution, Zero-DCE++ is about 16× faster than Zero-DCE on the CPU in all
  three evaluation runs (14 vs 241 ms here), and 1.9–2.8× faster on the GPU. At full resolution
  it is slower on the CPU, so the speed comes from the 1/4-resolution curve estimation.
- **Quality.** It never loses significantly.
  - eval15: LPIPS is better (−0.045, 15/15, significant); PSNR (+1.58 dB) is not significant.
  - LOL-v2 Real: PSNR, SSIM and LPIPS are significantly better.
  - LOL-v2 Synthetic (independent): no significant difference on any metric.
  - The LOL validation split is lower (15.53 vs 16.08 dB).
- **Fast pipeline.** Zero-DCE++ + denoiser is the best variant on eval15 (19.23 dB, LPIPS 0.208)
  and faster than the Zero-DCE pipeline (21.8 vs 30.2 ms on the GPU, about half the CPU time).

### Fully reference-free pipeline — feasible, at a measurable cost

**The gap.** With the denoiser's new selection rule, the only references still used are in
choosing the curve networks' epoch by validation PSNR: epoch 14 for Zero-DCE (from the base
project) and epoch 5 for Zero-DCE++.

**The fix.** Taking the last epoch (200, the fixed budget in config.yaml) needs no references,
and I fixed that choice before evaluating it. I retrained the gain denoiser on each last-epoch
curve network (`scripts/run_reference_free.ps1`; selected epochs 64 and 64).

**Cost: the last-epoch curves over-brighten** (brightness 0.567 vs 0.451 for the references):

| Fully reference-free vs PSNR-selected curves | eval15 | LOL-v2 Synthetic | LOL-v2 Real |
|---|---|---|---|
| Zero-DCE pipeline, PSNR | −2.03 dB (n.s.) | **−1.78 dB** | **−1.88 dB** |
| Zero-DCE pipeline, LPIPS | +0.020 (n.s.) | **+0.041** | **+0.022** |

On the 15 eval15 images these are not significant after correction; on both 100-image sets
they are.

**Still better than the bilateral filter perceptually:** the fully reference-free pipeline has
significantly better LPIPS than the bilateral filter on all three sets (eval15 −0.106, 15/15).
Its PSNR is about 2 dB lower (significant on LOL-v2). Descriptively, on eval15 its LPIPS (0.229)
and GT-mean PSNR (21.08) are also better than SCI's (0.339, 19.12) and RUAS's (0.270, 18.66);
this comparison was not pre-specified.

**For the report:** the method can run with no reference images at any step. Using references
only to pick the curve network's epoch is worth about 2 dB PSNR, mostly through brightness.

### H4: do the conclusions hold on data nothing was tuned on? — supported on LOL-v2 Synthetic

On the independent LOL-v2 Synthetic set:
- H1 holds (all four metrics significantly better than the bilateral filter).
- H2's negative result holds.
- H3's speed result holds, with no significant quality difference.
- The proposed pipeline beats RUAS on all metrics, but SCI has the better LOL-v2 Synthetic
  LPIPS score (0.233 vs 0.263).

The unpaired sets (DICM, LIME, MEF, NPE) were not tested. LOL-v2 Real does not count here (see
"Test sets").

### Compact comparison (`results/figures/comparison_compact.png`)

This is the figure to use in reports and slides. It shows Zero-DCE, Zero-DCE + bilateral, SCI
and the proposed pipeline on 665.png (the noisiest eval15 image) and 748.png, as full images
plus a zoomed crop. The crop is placed automatically where Zero-DCE's local noise exceeds the
reference's the most (`noisiest_window`), so it is not hand-picked.
- **Zero-DCE** turns the dark floor into coloured grain.
- **The bilateral filter** removes the grain but smears the edges.
- **SCI** stays dark (9.75 dB on 665.png).
- **The proposed pipeline** removes most of the grain and keeps the edges (LPIPS 0.318 vs 0.489
  for the bilateral filter on 665.png, 0.185 vs 0.363 on 748.png).
- **Limits:** some grain is left on the 748.png floor, every method loses the real carpet
  texture in the 665.png reference, and SCI's warmer tone gives it the higher PSNR on 748.png.

### Comparison grid (`results/figures/comparison_grid.png`)

Rows are images 1, 111, 23 and 748; there are 22 columns.
- **Histogram equalization and CLAHE** come out almost grey.
- **The Zero-DCE variants** have a blue-green cast compared with the warm references.
- **E=0.45** is washed out.
- **SCI** is too dark on the dark scenes (23.png: 7.60 dB).
- **RUAS** gives a warm tone. It matches 748.png's warm reference (21.27 dB, the best on that
  row), but is very dark on 23.png (8.95 dB) and clips highlights on 1.png.
- **The fully reference-free columns** are the brightest. They are best on the darkest image
  (23.png: 17.87 dB / 0.787), but over-bright on 748.png.

Zoomed in on the tiled wall of 748.png:
- **Plain Zero-DCE and the old-rule denoiser** show coloured speckle.
- **The bilateral filter** flattens the tile lines.
- **The gain and no-gain denoisers** are clean and keep the tile lines.

At grid size the gain and no-gain columns cannot be told apart.

### Caveats

- eval15 has 15 images. Several eval15 differences are not significant after correction even
  where the 100-image sets agree, so the LOL-v2 Synthetic results carry most of the weight.
- Results come from one training seed per model.
- The denoiser selection rule was changed after the first one failed.
- SCI and RUAS use the authors' released weights, which may have been trained on LOL images
  including eval15 inputs. They were not retrained under our protocol.
- The unpaired cross-dataset sets are still open.

## Threats to validity (for the report)

- **Neighbor2Neighbor assumes pixel-independent, zero-mean noise.** Real camera noise is
  partly correlated by demosaicing and processing, which may be why some low-frequency
  colour noise survives. A wider sampling stride or a pixel-shuffle downsampling step
  (as in AP-BSN) are possible fixes.
- **Small test set** (15 images in eval15): differences under about 1 dB are within the
  image-to-image spread, which is why LOL-v2 (100 pairs) is included. Only its Synthetic split
  is independent: 89 of the 100 LOL-v2 Real test inputs are LOL-v1 images, most of them in our
  training split (`scripts/check_overlap.py`).
- **Test-set overlap for published baselines.** SCI's and RUAS's released weights were trained
  on LOL (and, for SCI, LSRW) by their authors on unstated image lists. They may have seen the
  eval15 inputs, though not their references.
- **One training seed per model**: run-to-run variation of the denoisers is not measured.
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
