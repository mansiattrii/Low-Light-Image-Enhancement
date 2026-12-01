# Paired significance tests

- Two-sided Wilcoxon signed-rank test on per-image differences (A − B), `python -m src.stats`.
- Holm correction over all tests of one dataset (p Holm). Comparisons and metrics were fixed in `src/stats.py` before the tests were run.
- Wins: images where A is better (higher PSNR/SSIM, lower LPIPS). Diffs are A − B.

## LOL eval15

| Comparison (A vs B) | Metric | Mean diff | Median diff | A better | p | p Holm |
|---|---|---|---|---|---|---|
| H1 proposed vs bilateral | psnr | +0.042 | -0.010 | 7/15 | 0.6387 | 1.0000 |
| H1 proposed vs bilateral | ssim | +0.023 | +0.023 | 13/15 | 0.0004 | 0.0137 ** |
| H1 proposed vs bilateral | psnr_gt_mean | +0.200 | +0.116 | 11/15 | 0.0151 | 0.2261 |
| H1 proposed vs bilateral | lpips | -0.126 | -0.122 | 15/15 | <0.0001 | 0.0027 ** |
| H2 gain vs no gain | psnr | -0.022 | -0.017 | 2/15 | 0.0004 | 0.0137 ** |
| H2 gain vs no gain | ssim | +0.003 | +0.003 | 14/15 | 0.0054 | 0.1237 |
| H2 gain vs no gain | psnr_gt_mean | -0.033 | -0.033 | 3/15 | 0.0020 | 0.0544 |
| H2 gain vs no gain | lpips | -0.001 | -0.001 | 11/15 | 0.1639 | 1.0000 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | psnr | +1.583 | +2.213 | 11/15 | 0.0730 | 0.6372 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | ssim | +0.033 | +0.022 | 13/15 | 0.0026 | 0.0682 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | psnr_gt_mean | +0.679 | +0.777 | 10/15 | 0.2769 | 1.0000 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | lpips | -0.045 | -0.045 | 15/15 | <0.0001 | 0.0027 ** |
| Proposed vs SCI | psnr | +3.011 | +6.184 | 10/15 | 0.1514 | 1.0000 |
| Proposed vs SCI | ssim | +0.243 | +0.257 | 14/15 | 0.0002 | 0.0062 ** |
| Proposed vs SCI | psnr_gt_mean | +2.887 | +4.041 | 12/15 | 0.0084 | 0.1840 |
| Proposed vs SCI | lpips | -0.130 | -0.122 | 14/15 | 0.0006 | 0.0183 ** |
| Proposed vs RUAS | psnr | +1.419 | +2.930 | 10/15 | 0.3303 | 1.0000 |
| Proposed vs RUAS | ssim | +0.266 | +0.296 | 15/15 | <0.0001 | 0.0027 ** |
| Proposed vs RUAS | psnr_gt_mean | +3.352 | +4.284 | 13/15 | 0.0026 | 0.0682 |
| Proposed vs RUAS | lpips | -0.061 | -0.037 | 11/15 | 0.0125 | 0.2238 |
| Proposed fast vs SCI | psnr | +4.380 | +5.012 | 12/15 | 0.0103 | 0.2153 |
| Proposed fast vs SCI | ssim | +0.243 | +0.262 | 14/15 | 0.0001 | 0.0044 ** |
| Proposed fast vs SCI | psnr_gt_mean | +3.304 | +3.256 | 14/15 | 0.0026 | 0.0682 |
| Proposed fast vs SCI | lpips | -0.131 | -0.132 | 14/15 | 0.0001 | 0.0044 ** |
| Proposed fast vs RUAS | psnr | +2.788 | +4.265 | 11/15 | 0.0103 | 0.2153 |
| Proposed fast vs RUAS | ssim | +0.265 | +0.259 | 15/15 | <0.0001 | 0.0027 ** |
| Proposed fast vs RUAS | psnr_gt_mean | +3.769 | +3.744 | 14/15 | 0.0012 | 0.0325 ** |
| Proposed fast vs RUAS | lpips | -0.062 | -0.053 | 14/15 | 0.0006 | 0.0183 ** |
| Selection rule: new vs old | psnr | +0.629 | +0.468 | 14/15 | 0.0002 | 0.0062 ** |
| Selection rule: new vs old | ssim | +0.213 | +0.223 | 15/15 | <0.0001 | 0.0027 ** |
| Selection rule: new vs old | psnr_gt_mean | +1.165 | +0.959 | 15/15 | <0.0001 | 0.0027 ** |
| Selection rule: new vs old | lpips | -0.121 | -0.123 | 15/15 | <0.0001 | 0.0027 ** |
| Reference-free proposed vs bilateral | psnr | -1.986 | -2.875 | 3/15 | 0.0151 | 0.2261 |
| Reference-free proposed vs bilateral | ssim | +0.003 | -0.002 | 6/15 | 0.8040 | 1.0000 |
| Reference-free proposed vs bilateral | psnr_gt_mean | -0.729 | -0.918 | 4/15 | 0.0637 | 0.6372 |
| Reference-free proposed vs bilateral | lpips | -0.106 | -0.104 | 15/15 | <0.0001 | 0.0027 ** |
| Reference-free vs PSNR-selected curves | psnr | -2.028 | -2.902 | 3/15 | 0.0103 | 0.2153 |
| Reference-free vs PSNR-selected curves | ssim | -0.019 | -0.024 | 4/15 | 0.0637 | 0.6372 |
| Reference-free vs PSNR-selected curves | psnr_gt_mean | -0.929 | -1.393 | 4/15 | 0.0302 | 0.3618 |
| Reference-free vs PSNR-selected curves | lpips | +0.020 | +0.023 | 3/15 | 0.0124 | 0.2238 |
| Reference-free fast vs PSNR-selected curves | psnr | -4.056 | -6.594 | 3/15 | 0.0125 | 0.2238 |
| Reference-free fast vs PSNR-selected curves | ssim | -0.038 | -0.038 | 4/15 | 0.1688 | 1.0000 |
| Reference-free fast vs PSNR-selected curves | psnr_gt_mean | -3.286 | -4.544 | 4/15 | 0.0151 | 0.2261 |
| Reference-free fast vs PSNR-selected curves | lpips | +0.030 | +0.040 | 4/15 | 0.0554 | 0.6089 |

## LOL-v2 Real_captured test (in-distribution)

| Comparison (A vs B) | Metric | Mean diff | Median diff | A better | p | p Holm |
|---|---|---|---|---|---|---|
| H1 proposed vs bilateral | psnr | -0.046 | -0.035 | 23/100 | <0.0001 | <0.0001 ** |
| H1 proposed vs bilateral | ssim | +0.026 | +0.021 | 71/100 | <0.0001 | <0.0001 ** |
| H1 proposed vs bilateral | psnr_gt_mean | +0.251 | +0.217 | 65/100 | <0.0001 | <0.0001 ** |
| H1 proposed vs bilateral | lpips | -0.171 | -0.178 | 100/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | psnr | -0.021 | -0.011 | 15/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | ssim | +0.002 | +0.002 | 63/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | psnr_gt_mean | -0.034 | -0.033 | 22/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | lpips | +0.001 | +0.002 | 32/100 | 0.0031 | 0.0219 ** |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | psnr | +1.539 | +1.886 | 72/100 | <0.0001 | <0.0001 ** |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | ssim | +0.046 | +0.041 | 95/100 | <0.0001 | <0.0001 ** |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | psnr_gt_mean | +0.326 | -0.319 | 48/100 | 0.0868 | 0.4342 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | lpips | -0.064 | -0.065 | 99/100 | <0.0001 | <0.0001 ** |
| Proposed vs SCI | psnr | -1.532 | -3.580 | 44/100 | 0.0508 | 0.3049 |
| Proposed vs SCI | ssim | +0.206 | +0.176 | 89/100 | <0.0001 | <0.0001 ** |
| Proposed vs SCI | psnr_gt_mean | +2.863 | +3.969 | 77/100 | <0.0001 | <0.0001 ** |
| Proposed vs SCI | lpips | -0.065 | -0.078 | 65/100 | <0.0001 | 0.0003 ** |
| Proposed vs RUAS | psnr | +0.480 | -0.968 | 46/100 | 0.4556 | 1.0000 |
| Proposed vs RUAS | ssim | +0.253 | +0.235 | 100/100 | <0.0001 | <0.0001 ** |
| Proposed vs RUAS | psnr_gt_mean | +3.438 | +3.384 | 84/100 | <0.0001 | <0.0001 ** |
| Proposed vs RUAS | lpips | -0.067 | -0.065 | 84/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs SCI | psnr | -0.340 | +1.236 | 54/100 | 0.4191 | 1.0000 |
| Proposed fast vs SCI | ssim | +0.217 | +0.252 | 90/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs SCI | psnr_gt_mean | +2.752 | +3.170 | 89/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs SCI | lpips | -0.068 | -0.081 | 68/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | psnr | +1.673 | +2.090 | 73/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | ssim | +0.264 | +0.274 | 100/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | psnr_gt_mean | +3.327 | +3.377 | 94/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | lpips | -0.070 | -0.067 | 92/100 | <0.0001 | <0.0001 ** |
| Selection rule: new vs old | psnr | +0.673 | +0.334 | 77/100 | <0.0001 | <0.0001 ** |
| Selection rule: new vs old | ssim | +0.245 | +0.244 | 100/100 | <0.0001 | <0.0001 ** |
| Selection rule: new vs old | psnr_gt_mean | +1.425 | +1.640 | 98/100 | <0.0001 | <0.0001 ** |
| Selection rule: new vs old | lpips | -0.127 | -0.112 | 94/100 | <0.0001 | <0.0001 ** |
| Reference-free proposed vs bilateral | psnr | -1.921 | -2.213 | 15/100 | <0.0001 | <0.0001 ** |
| Reference-free proposed vs bilateral | ssim | +0.002 | -0.001 | 48/100 | 0.9411 | 1.0000 |
| Reference-free proposed vs bilateral | psnr_gt_mean | -0.108 | -0.270 | 42/100 | 0.3559 | 1.0000 |
| Reference-free proposed vs bilateral | lpips | -0.149 | -0.152 | 100/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | psnr | -1.875 | -2.173 | 13/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | ssim | -0.024 | -0.037 | 22/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | psnr_gt_mean | -0.360 | -0.701 | 38/100 | 0.0022 | 0.0177 ** |
| Reference-free vs PSNR-selected curves | lpips | +0.022 | +0.027 | 16/100 | <0.0001 | <0.0001 ** |
| Reference-free fast vs PSNR-selected curves | psnr | -3.902 | -4.073 | 16/100 | <0.0001 | <0.0001 ** |
| Reference-free fast vs PSNR-selected curves | ssim | -0.051 | -0.053 | 23/100 | <0.0001 | <0.0001 ** |
| Reference-free fast vs PSNR-selected curves | psnr_gt_mean | -2.329 | -2.180 | 28/100 | <0.0001 | <0.0001 ** |
| Reference-free fast vs PSNR-selected curves | lpips | +0.033 | +0.035 | 24/100 | <0.0001 | <0.0001 ** |

## LOL-v2 Synthetic test (independent)

| Comparison (A vs B) | Metric | Mean diff | Median diff | A better | p | p Holm |
|---|---|---|---|---|---|---|
| H1 proposed vs bilateral | psnr | +0.070 | +0.028 | 64/100 | <0.0001 | 0.0004 ** |
| H1 proposed vs bilateral | ssim | +0.085 | +0.072 | 99/100 | <0.0001 | <0.0001 ** |
| H1 proposed vs bilateral | psnr_gt_mean | +0.405 | +0.362 | 98/100 | <0.0001 | <0.0001 ** |
| H1 proposed vs bilateral | lpips | -0.137 | -0.126 | 100/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | psnr | -0.027 | -0.021 | 5/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | ssim | -0.002 | -0.002 | 22/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | psnr_gt_mean | -0.036 | -0.030 | 21/100 | <0.0001 | <0.0001 ** |
| H2 gain vs no gain | lpips | +0.004 | +0.004 | 18/100 | <0.0001 | <0.0001 ** |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | psnr | +0.038 | +0.065 | 51/100 | 0.5202 | 1.0000 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | ssim | +0.003 | -0.000 | 50/100 | 0.8366 | 1.0000 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | psnr_gt_mean | -0.369 | +0.152 | 56/100 | 0.4515 | 1.0000 |
| H3 Zero-DCE++ (1/4) vs Zero-DCE | lpips | +0.007 | +0.003 | 47/100 | 0.0807 | 0.7262 |
| Proposed vs SCI | psnr | -0.049 | -1.191 | 40/100 | 0.5360 | 1.0000 |
| Proposed vs SCI | ssim | +0.034 | +0.005 | 54/100 | 0.0473 | 0.4911 |
| Proposed vs SCI | psnr_gt_mean | +1.958 | +1.637 | 59/100 | 0.0006 | 0.0080 ** |
| Proposed vs SCI | lpips | +0.030 | +0.031 | 35/100 | 0.0005 | 0.0070 ** |
| Proposed vs RUAS | psnr | +1.968 | +1.474 | 71/100 | <0.0001 | <0.0001 ** |
| Proposed vs RUAS | ssim | +0.138 | +0.152 | 92/100 | <0.0001 | <0.0001 ** |
| Proposed vs RUAS | psnr_gt_mean | +2.815 | +1.848 | 75/100 | <0.0001 | <0.0001 ** |
| Proposed vs RUAS | lpips | -0.101 | -0.105 | 91/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs SCI | psnr | -0.078 | -0.756 | 44/100 | 0.9124 | 1.0000 |
| Proposed fast vs SCI | ssim | +0.016 | +0.004 | 50/100 | 0.1343 | 1.0000 |
| Proposed fast vs SCI | psnr_gt_mean | +1.468 | +2.340 | 65/100 | <0.0001 | 0.0011 ** |
| Proposed fast vs SCI | lpips | +0.051 | +0.050 | 27/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | psnr | +1.939 | +2.057 | 88/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | ssim | +0.120 | +0.129 | 96/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | psnr_gt_mean | +2.325 | +2.528 | 84/100 | <0.0001 | <0.0001 ** |
| Proposed fast vs RUAS | lpips | -0.080 | -0.083 | 94/100 | <0.0001 | <0.0001 ** |
| Selection rule: new vs old | psnr | -0.140 | -0.131 | 8/100 | <0.0001 | <0.0001 ** |
| Selection rule: new vs old | ssim | +0.001 | +0.002 | 61/100 | 0.1949 | 1.0000 |
| Selection rule: new vs old | psnr_gt_mean | -0.024 | -0.024 | 34/100 | 0.0016 | 0.0203 ** |
| Selection rule: new vs old | lpips | +0.033 | +0.029 | 15/100 | <0.0001 | <0.0001 ** |
| Reference-free proposed vs bilateral | psnr | -1.709 | -1.747 | 5/100 | <0.0001 | <0.0001 ** |
| Reference-free proposed vs bilateral | ssim | +0.056 | +0.052 | 84/100 | <0.0001 | <0.0001 ** |
| Reference-free proposed vs bilateral | psnr_gt_mean | -0.901 | -0.941 | 14/100 | <0.0001 | <0.0001 ** |
| Reference-free proposed vs bilateral | lpips | -0.095 | -0.094 | 99/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | psnr | -1.780 | -1.767 | 3/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | ssim | -0.029 | -0.026 | 11/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | psnr_gt_mean | -1.306 | -1.359 | 7/100 | <0.0001 | <0.0001 ** |
| Reference-free vs PSNR-selected curves | lpips | +0.041 | +0.040 | 0/100 | <0.0001 | <0.0001 ** |
| Reference-free fast vs PSNR-selected curves | psnr | -1.031 | -1.044 | 37/100 | 0.0233 | 0.2790 |
| Reference-free fast vs PSNR-selected curves | ssim | +0.003 | -0.008 | 46/100 | 0.6475 | 1.0000 |
| Reference-free fast vs PSNR-selected curves | psnr_gt_mean | -2.954 | -2.585 | 11/100 | <0.0001 | <0.0001 ** |
| Reference-free fast vs PSNR-selected curves | lpips | +0.007 | +0.020 | 36/100 | 0.0446 | 0.4911 |

** p Holm < 0.05.
