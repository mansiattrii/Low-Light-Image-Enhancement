# Research Experiments E1-E5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run E1-E4 training, E5 evaluation (and E6 if data exists), write up H1-H4, commit and push.

**Architecture:** No code changes. Run existing CLIs (`src.train`, `src.train_denoiser`, `src.evaluate`, `src.figures`, `src.benchmark`) on the RTX 3060, log to `logs/`, record decisions in `docs/run_log.md`.

**Tech Stack:** Python 3.11 venv, torch 2.14.1 CUDA (cu132), LOL v1.

**Spec:** RESEARCH.md ("Running the experiments", "What to look at in the results") plus the user's task list.

## Global Constraints

- Never change hyperparameters (config.yaml untouched; only `--device cuda --num-workers 0`, `--output-dir` and the RESEARCH.md enhancer flags).
- Order: E1, E2, E3, E4. E4 depends on E1.
- Crash: resume once from last.pth; second failure or NaN loss: skip dependants, log why.
- Commit: weights/zerodcepp.pth, weights/denoiser*.pth, results/, RESEARCH.md, docs/run_log.md, logs/. Never data/ or checkpoints/.

## Review Focus

- NaN loss not caught by the trainer: check history.csv for `nan` after every run.
- Silent CPU fallback: pass `--device cuda` explicitly so a missing GPU fails.
- Stale weights: copy `best/denoiser` file only after a run completes; verify timestamps.
- Evaluation picking up variants that did not train: check results.md method list.
- Overclaiming on 15 test images: keep the caveat, report per-image spread.

---

### Task 1: Setup
- [ ] venv, requirements-research.txt, CUDA torch; `torch.cuda.is_available()` is True
- [ ] data/LOL our485 = 485 pairs, eval15 = 15 pairs
- [ ] `pytest -q` and `ruff check .` pass

### Task 2: E1 Zero-DCE++ -> weights/zerodcepp.pth
### Task 3: E2 gain denoiser -> weights/denoiser.pth
### Task 4: E3 no-gain denoiser -> weights/denoiser_nogain.pth
### Task 5: E4 denoiser on Zero-DCE++ -> weights/denoiser_pp.pth
Each: run to `logs/<exp>.log`, verify exit 0 and no NaN in history, copy weights.

### Task 6: Evaluate
- [ ] `python -m src.evaluate`, `--split val`, `python -m src.figures`; benchmark only if a config dataset exists under data/

### Task 7: Results section in RESEARCH.md (H1-H3, H4 if E6) from results/results.md; describe comparison_grid.png

### Task 8: Summary at top of docs/run_log.md; commit listed files; push.
