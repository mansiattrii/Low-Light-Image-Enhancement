# Run log

## Summary (updated 2026-12-02)

**What ran.** Everything planned except the unpaired cross-dataset sets and the optional E7.
Times are wall-clock on the RTX 3060 Laptop GPU.

| Run | Result | Time |
|---|---|---|
| E1 Zero-DCE++ (`weights/zerodcepp.pth`) | done; best val PSNR at epoch 5 of 200 | 28.3 min |
| E2/E3/E4, first rule (full val N2N loss) | done (E4 needed one resume); **every run selected epoch 1** | 17.3 / 16.8 / ~16.5 min |
| Selection rule replaced by the val N2N reconstruction term (code + test) | 131 tests pass, ruff clean | |
| E2r/E3r/E4r retrained (`weights/denoiser.pth`, `denoiser_nogain.pth`, `denoiser_pp.pth`) | selected epochs 30 / 37 / 24, no NaN | 17.6 / 17.2 / ~16.7 min |
| E5 evaluate eval15 + val, figures | done | 4.2 + 8.6 + 0.8 min |
| E6 benchmark on LOL-v2 Real + Synthetic (100 pairs each) | done | 20.5 min |

**Key numbers** (eval15: PSNR / SSIM / LPIPS / noise σ; the references' noise σ is 1.88):

| Method | PSNR | SSIM | LPIPS | Noise σ |
|---|---|---|---|---|
| Zero-DCE | 16.88 | 0.525 | 0.389 | 9.88 |
| Bilateral | 17.82 | 0.745 | 0.334 | 0.58 |
| **Proposed** | 17.86 | 0.767 | 0.209 | 1.41 |
| No-gain | 17.89 | 0.764 | 0.209 | 1.48 |
| Old-rule proposed | 17.24 | 0.554 | 0.330 | 8.19 |
| Zero-DCE++ (1/4 scale) | 18.46 | 0.558 | 0.343 | – |
| **Zero-DCE++ + denoiser** | 19.23 | 0.767 | 0.208 | 1.20 |

Zero-DCE++ at 1/4 scale runs in 17.5 ms on the CPU vs 285.5 ms for Zero-DCE (16×).

On LOL-v2 Real, the proposed model vs the bilateral filter is 15.83 vs 15.88 dB, with LPIPS
0.243 vs 0.414 (better on 100/100 images).

**Hypotheses:**
- **H1: supported.** Same PSNR as the bilateral filter, LPIPS better on every image of eval15
  and of both LOL-v2 sets, noise near the references' level.
- **H2: not supported.** The gain map changes PSNR by −0.02 to −0.05 dB, including on the
  darkest images.
- **H3: supported.** About 16× faster on the CPU and 2–3× on the GPU, with equal or better
  quality on eval15 and LOL-v2. The val split is the exception, and the checkpoint is from epoch 5.
- **H4: supported on LOL-v2.** Unpaired sets not tested.

**Problems:**
1. The original reference-free selection chose epoch 1 in every run; it is fixed with the new
   rule, but the new rule was adopted after seeing the old one fail.
2. Claude Code's low-memory safeguard stopped background training twice (E4, E4r); both runs
   were resumed from `last.pth`.
3. Smart App Control blocked the README's cu132 torch wheel, so torch 2.14.1+cu130 was used.
   Smart App Control was not changed.
4. Windows PowerShell 5.1 wrote UTF-16 logs once; they were recovered.
5. Git had no identity configured; commits use this repo's existing author name and email,
   passed per commit.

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

### 2026-12-02: follow-up ("do it": finish E4, replace the selection rule, add LOL-v2)

- **E4 finished.** I resumed the original command from `checkpoints/noise_aware_pp/last.pth`
  (epoch 79 → 100, 4.2 min; 896 s of training in total, no NaN). As expected, the old rule chose
  epoch 1. Saved as `weights/denoiser_pp_n2nsel.pth`. I renamed the old E2/E3 weights to
  `weights/denoiser_n2nsel.pth` and `weights/denoiser_nogain_n2nsel.pth`.
- **New selection rule, decided before retraining:** lowest validation N2N reconstruction term
  (`select_by: n2n_rec`, now the default in config.yaml and in `src/train_denoiser.py`).
  `validate` now also reports `val_n2n_rec`. The old `n2n` and `psnr` rules are still options.
  Test-first: `test_train_denoiser_selects_by_reconstruction_term` failed ("select_by must be
  one of ('n2n', 'psnr')"), then passed. Full suite 131 passed; ruff check and format clean. No
  hyperparameter changed.
- **Retraining E2r/E3r/E4r** (`scripts/run_rec_selection.ps1`, output `checkpoints/*_rec`).
  Selected epochs: 30, 37 and 24; validation PSNR at those epochs is 17.34 / 17.34 / 16.17
  (within 0.03 dB of each run's best); val noise σ 1.68 / 1.80 / 1.35. No NaN. Training time:
  1,021 / 994 / 959 s (17.6 / 17.2 / ~16 min wall). Claude Code's low-memory safeguard stopped the
  background chain again, after E4r's epoch 97. Since you had asked for these runs to finish, I
  resumed E4r in the foreground (epochs 98–100, 0.7 min). Weights were copied and checked
  identical to `checkpoints/*_rec/denoiser.pth`.
- **Log encoding:** `powershell -File` (Windows PowerShell 5.1) appended UTF-16 to the
  E2r/E3r/E4r logs. My first conversion attempt garbled them, and I then recovered them to clean
  ASCII. All 100 epoch lines per run are present and spot-checked against `history.csv`. The
  tqdm progress bars were dropped from these three logs, and one merged line in E4r was split.
  The script now writes UTF-8.
- **LOL-v2** from the authors' Google Drive link in https://github.com/flyywh/CVPR-2020-Semi-Low-Light
  (file id `1dzuLCk9_gE2bFF222n3-7GVUlSVHpMYC`, 1,046,491,030 bytes). The layout matches
  config.yaml. I extracted only the Test PNGs: Real_captured and Synthetic, 100 Low/Normal pairs
  each. `data/` stays untracked. The unpaired sets (DICM/LIME/MEF/NPE) were not downloaded.
- config.yaml evaluation variants: the `run_dir`s now point at the `_rec` runs, and I added
  `zerodce_noise_aware_n2nsel` (old rule) as a selection-rule ablation row.
- **E5 rerun:** eval15 4.2 min, val 8.6 min, figures 0.8 min, all exit 0. The base methods'
  PSNR/SSIM are unchanged. CPU timings are about 1.45× slower than on 12-01 across all methods
  (busier PC).
- **E6:** `python -m src.benchmark --datasets lolv2_real lolv2_synthetic`, 20.5 min, exit 0
  (`logs/benchmark.log`, `results/benchmark/`). It ran in the background while I waited in
  the foreground, to avoid the idle low-memory stop.
- RESEARCH.md: Results rewritten for the new rule (H1–H4), the method text and E7 updated, and
  the commands for the `_rec` runs added. `results/diagnostic_last_epoch/` (from 12-01) is
  kept as is.
