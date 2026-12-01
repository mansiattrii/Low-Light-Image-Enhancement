# Run log

## Summary (2026-12-01)

**What ran.** Setup → E1, E2, E3 completed; E4 stopped early; E5 evaluation and figures; E6 not
run. Durations are wall-clock on the RTX 3060 Laptop GPU:

| Run | Status | Time | Selected checkpoint |
|---|---|---|---|
| E1 Zero-DCE++ (`weights/zerodcepp.pth`) | done, no NaN | 28.3 min (200 epochs, ~8 s each) | epoch 5 (best val PSNR 15.66) |
| E2 gain denoiser (`weights/denoiser.pth`) | done, no NaN | 17.3 min (100 epochs, ~10 s each) | **epoch 1** (lowest val N2N) |
| E3 no-gain denoiser (`weights/denoiser_nogain.pth`) | done, no NaN | 16.8 min | **epoch 1** |
| E4 gain denoiser on Zero-DCE++ | **stopped at epoch 78/100** (PC low on memory) | ~12 min | not copied |
| E5 `evaluate`, `evaluate --split val`, `figures` | done | 2.6 + 5.6 + 0.6 min | |
| E6 `benchmark` | not run: no benchmark data in `data/` | | |

**Key numbers (eval15, 15 images).**
- Zero-DCE: 16.88 dB / SSIM 0.525 / LPIPS 0.389 / noise σ 9.88.
- Bilateral: 17.82 / 0.745 / 0.334 / 0.58.
- Proposed (prescribed epoch 1): 17.24 / 0.554 / 0.330 / 8.19.
- No-gain (epoch 1): 16.90 / 0.540 / 0.312 / 8.93.
- Zero-DCE++ at 1/4 scale: 18.46 / 0.558 / 0.343, 11.8 ms CPU vs 194.8 ms for Zero-DCE.
- Diagnostic, epoch-100 proposed: 17.91 / 0.765 / **0.196** / 2.16 (references 1.88).

**Hypotheses** (full write-up in RESEARCH.md, "Results"):
- **H1**: not supported as prescribed, because the selected denoiser is untrained. The post-hoc
  epoch-100 diagnostic supports it: PSNR on par (+0.09 dB), better SSIM, and LPIPS better on
  15 of 15 images.
- **H2**: not supported. The gain map's effect is tiny, and on the darkest images it goes the
  wrong way.
- **H3**: speed supported (16.5× on the CPU, 1.9× on the GPU at 1/4 scale). Quality was not lower
  on eval15 (it was higher), but it was lower on the validation split.
- **H4**: not tested.

**Problems.**
1. **The reference-free N2N checkpoint selection picks epoch 1 in every denoiser run.** This is
   the main issue to fix before the report; see the E2 entry.
2. E4 was stopped by Claude Code's low-memory safeguard and not resumed. To finish it, rerun
   the E4 command; it resumes from `checkpoints/noise_aware_pp/last.pth`.
3. Smart App Control blocked the README's cu132 torch wheel; I used torch 2.14.1+cu130.
   Smart App Control is unchanged.
4. Zero-DCE++ selection by validation PSNR chose epoch 5 of 200.
5. LOL was not on the PC; I downloaded it from the official page.

<!-- end of summary -->

## Decisions and events (chronological)

- 2026-12-01 16:28: Started autonomous run on branch `claude/clever-babbage-ownvdx`. Plan:
  `docs/superpowers/plans/2026-12-01-research-experiments.md`.
- `data/LOL` was not present on this PC. I downloaded LOL v1 from the Google Drive link on the
  official project page (https://daooshee.github.io/BMVC2018website/, file id
  `157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB`, 347,426,968 bytes) and extracted only the PNGs of
  `our485/{low,high}` and `eval15/{low,high}` into `data/LOL` (skipping `__MACOSX` and
  `.DS_Store`). Check: our485 has 485 matched pairs, eval15 has 15, and all 35 files in
  `data/splits/val.txt` exist. `data/` stays untracked.
- All training commands are the RESEARCH.md commands plus `--device cuda --num-workers 0`.
  `--device cuda` makes a missing GPU fail instead of falling back to CPU. `--num-workers 0` matches
  the README's earlier Windows GPU runs (data-loader worker count is not a model
  hyperparameter; the crops are seeded per epoch). config.yaml is not changed.
- `src.train` has no NaN guard, so after each run I check `history.csv` for NaN.
- Setup: Python 3.11 venv, `pip install -r requirements-research.txt`.
  - **Smart App Control is On on this PC** and blocked unsigned native files with no reputation.
    The cu132 torch wheel from the README failed to import (`WinError 4551 ... c10_cuda.dll`,
    CodeIntegrity event 3077/3118). I did not change Smart App Control; switching it off is a
    system security decision for the owner. I installed the **cu130** build of the same
    version instead (`torch==2.14.1+cu130`, driver supports CUDA 13.5), which loads:
    `torch.cuda.is_available() == True`, device "NVIDIA GeForce RTX 3060 Laptop GPU".
  - pyiqa pulled in `opencv-python` 5.1, which overwrote the pinned
    `opencv-python-headless==5.0.0.93` in the shared `cv2/` folder and was blocked too.
    I uninstalled both and reinstalled the pinned headless 5.0.0.93 (`pip check` now warns that
    facexlib, a pyiqa dependency, wants opencv-python; not used by this project).
  - matplotlib's `ft2font` was blocked once and imported fine a few minutes later (SAC's
    reputation lookup is not consistent). pandas (`dtypes`) is still blocked; the project
    does not import it.
  - `pytest -q`: 130 passed. `ruff check .`: all checks passed. Logs: `logs/setup_*.log`.
- **E1 (Zero-DCE++)**: 16:43-17:11, 28.3 min wall (1,599 s of training, about 8 s/epoch), exit 0, no
  NaN in `history.csv`. Log: `logs/E1_zerodcepp.log`. Validation PSNR peaked at **epoch 5**
  (15.66 dB, SSIM 0.449), then settled around 13.5-15 dB while the zero-reference loss kept
  falling (train 2.95 -> 0.53). `src.train` keeps the best-validation-PSNR epoch, so
  `weights/zerodcepp.pth` is the epoch-5 model (checked equal to `best.pth`). I did not change
  the selection rule. Note for the report: this is a very early epoch, and the training
  objective and PSNR disagree (as in the base project's best-vs-last analysis).
- **E2 (gain-conditioned denoiser on Zero-DCE)**: 17:11-17:29, 17.3 min wall (1,005 s of training,
  about 10 s/epoch), exit 0, no NaN. Log: `logs/E2_noise_aware.log`.
  **Problem: the reference-free selection (lowest validation N2N loss) chose epoch 1.**
  Validation N2N: epoch 1 0.0143, epoch 2 0.0160, epoch 100 0.0161; it never returned below
  epoch 1. Meanwhile the reference metrics improved a lot: PSNR 16.44 -> 17.29, SSIM 0.457 -> 0.732,
  output noise σ 10.5 -> 2.5. Likely cause: `validate` evaluates the N2N loss with the final
  γ = 2, and the regularization term is zero for a mapping close to identity, so an almost
  untrained denoiser scores best. I copied `denoiser.pth` as RESEARCH.md says (it is the
  epoch-1 model) and did not change the selection rule or any hyperparameter. Decision: after
  the prescribed evaluation, also evaluate the epoch-100 `last.pth` models as a separately
  labelled diagnostic, so the write-up can tell the method apart from the selection rule.
- **E3 (same denoiser, no gain map)**: 17:29-17:46, 16.8 min wall (973 s of training), exit 0, no NaN.
  Log: `logs/E3_noise_aware_nogain.log`. Same selection problem: best validation N2N at **epoch 1**
  (0.0142; PSNR 16.30, SSIM 0.450, noise 11.6). Epoch 100: N2N 0.0161, PSNR 17.28, SSIM 0.730,
  noise 2.55. `weights/denoiser_nogain.pth` is the epoch-1 model, as RESEARCH.md prescribes.
- E6 (H4): no dataset from `benchmark.datasets` exists under `data/` (only `data/LOL`), so
  `src.benchmark` is not run, as instructed. I did not download extra datasets.
- **E4 (gain denoiser on Zero-DCE++ at 1/4 scale)**: started 17:46; **stopped by Claude Code
  during epoch 79 of 100 because the PC was critically low on memory** (a harness safeguard,
  not a training error or NaN; no traceback in `logs/E4_noise_aware_pp.log`). Up to epoch 40
  it showed the same pattern as E2/E3: best validation N2N at epoch 1 (0.0074; PSNR 15.59,
  noise 9.0); epoch 40: PSNR 16.09, SSIM 0.685, noise 1.57. Afterwards: 3.4 GB of 15.8 GB RAM
  free, 4.2 GB commit free, no Python process left. **Decision:** the harness says not to
  restart a job it stopped for memory unless the owner asks, and the "resume once" rule is for
  crashes, so I did not resume E4 and did not copy its partial `denoiser.pth`. The run
  resumes from `checkpoints/noise_aware_pp/last.pth` with the same command (see RESEARCH.md
  E4). Consequence: `zerodcepp_noise_aware` is missing from the results. H3 is answered from
  `zerodcepp` / `zerodcepp_s4` vs `zerodce` (E1). No other run depends on E4.
- E4 timing: started 17:46:28; I recorded the stop at 17:58:49 (~12 min, 78 epochs completed at
  ~9 s/epoch).
- **E5**: `python -m src.evaluate` (eval15, 2.6 min, exit 0), `python -m src.evaluate --split val`
  (5.6 min, exit 0), `python -m src.figures` (0.6 min, exit 0). Logs: `logs/eval_eval15.log`,
  `logs/eval_val.log`, `logs/figures.log`. `zerodcepp_noise_aware` was skipped (no
  `weights/denoiser_pp.pth`). The base methods reproduce the committed PSNR/SSIM exactly (for
  example zerodce 16.88 / 0.525); only the timings changed. LPIPS downloaded the AlexNet weights
  from download.pytorch.org on first use. `src.figures` copied the training logs of the
  **unfinished** E4 run (78 epochs) into `results/training/zerodcepp_noise_aware/`; I left them
  there, labelled by this note.
- **Diagnostic (not one of E1-E7):** evaluated each denoiser's `last.pth` (E2/E3 epoch 100, E4
  epoch 78) with `results/diagnostic_last_epoch/make_config.py`, then
  `python -m src.evaluate --config results/diagnostic_last_epoch/config_diagnostic.yaml`
  (1.9 min, log `logs/eval_diagnostic_last_epoch.log`). Output goes to
  `results/diagnostic_last_epoch/`, separate from the main tables. Nothing was retrained, and
  config.yaml is unchanged.
- RESEARCH.md: added a "Results" section (H1-H4, per-image H2 analysis on the darkest images,
  description of the comparison grid, small-test-set caveat).
- Final checks: `pytest -q` 130 passed, `ruff check .` clean (`logs/final_*.log`).
- Committed: weights/zerodcepp.pth, weights/denoiser.pth, weights/denoiser_nogain.pth, results/,
  RESEARCH.md, docs/ (this log and the plan), logs/. Not committed: data/, checkpoints/, .venv/.
