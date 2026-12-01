# Cross-dataset benchmark: read this first

`python scripts/check_overlap.py` (2026-12-02) found:

- **LOL-v2 Real_captured test is not independent of LOL-v1.** 89 of its 100 low-light inputs
  are pixel-identical to LOL-v1 images: 83 in our training split, 3 in our validation split and
  3 in eval15. 91 of its references match a LOL-v1 scene. The remaining 9 images come from only
  3 new scenes. Every learned method here, including the SCI and RUAS weights (trained on LOL),
  has seen these inputs during unsupervised training, though not their references. Read
  `lolv2_real.md` as an **in-distribution** result, despite the "nothing tuned on it" line that
  `src/benchmark.py` writes into its header.
- **LOL-v2 Synthetic test is independent.** No input is identical to a LOL-v1 image, and no
  reference correlates above 0.886 with one. It is the only cross-dataset result here (H4).
