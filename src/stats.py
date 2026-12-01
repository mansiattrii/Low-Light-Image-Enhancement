"""Paired significance tests on the per-image results (Wilcoxon signed-rank, Holm correction).

Each comparison pairs two methods image by image on the same test set. The comparisons and
metrics are fixed below, before looking at p-values; Holm's step-down correction is applied over
all tests of one dataset. Usage:

    python -m src.stats        # -> results/significance.md and results/significance.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

METRICS = ["psnr", "ssim", "psnr_gt_mean", "lpips"]
LOWER_IS_BETTER = {"lpips"}

# (label, method A, method B): the question is whether A differs from B.
COMPARISONS = [
    ("H1 proposed vs bilateral", "zerodce_noise_aware", "zerodce_bilateral"),
    ("H2 gain vs no gain", "zerodce_noise_aware", "zerodce_n2n_nogain"),
    ("H3 Zero-DCE++ (1/4) vs Zero-DCE", "zerodcepp_s4", "zerodce"),
    ("Proposed vs SCI", "zerodce_noise_aware", "sci"),
    ("Proposed vs RUAS", "zerodce_noise_aware", "ruas"),
    ("Proposed fast vs SCI", "zerodcepp_noise_aware", "sci"),
    ("Proposed fast vs RUAS", "zerodcepp_noise_aware", "ruas"),
    ("Selection rule: new vs old", "zerodce_noise_aware", "zerodce_noise_aware_n2nsel"),
    ("Reference-free proposed vs bilateral", "zerodce_last_noise_aware", "zerodce_bilateral"),
    ("Reference-free vs PSNR-selected curves", "zerodce_last_noise_aware", "zerodce_noise_aware"),
    (
        "Reference-free fast vs PSNR-selected curves",
        "zerodcepp_last_noise_aware",
        "zerodcepp_noise_aware",
    ),
]

DATASETS = {
    "LOL eval15": "results/results_per_image.csv",
    # 89 of these 100 inputs are LOL-v1 images (scripts/check_overlap.py): in-distribution.
    "LOL-v2 Real_captured test (in-distribution)": "results/benchmark/lolv2_real_per_image.csv",
    "LOL-v2 Synthetic test (independent)": "results/benchmark/lolv2_synthetic_per_image.csv",
}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired_test(a: np.ndarray, b: np.ndarray, higher_is_better: bool) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test of A - B; ``wins`` counts images where A is better."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    wins = int(np.sum(diff > 0) if higher_is_better else np.sum(diff < 0))
    p = 1.0 if np.all(diff == 0) else float(wilcoxon(a, b).pvalue)
    return {
        "n": len(diff),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "wins": wins,
        "p": p,
    }


def compare(
    per_image: str | Path, pairs: list[tuple[str, str]], metrics: list[str]
) -> list[dict[str, Any]]:
    """Run every (A, B) pair on every metric; pairs with a missing method are skipped."""
    values: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with open(per_image, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values[row["method"]][row["image"]] = row
    rows = []
    for a, b in pairs:
        if a not in values or b not in values:
            continue
        images = sorted(set(values[a]) & set(values[b]))
        for metric in metrics:
            x = np.array([float(values[a][i][metric]) for i in images])
            y = np.array([float(values[b][i][metric]) for i in images])
            result = paired_test(x, y, higher_is_better=metric not in LOWER_IS_BETTER)
            rows.append({"a": a, "b": b, "metric": metric, **result})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return rows


def _format_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def write_report(results: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    labels = {(a, b): label for label, a, b in COMPARISONS}
    lines = [
        "# Paired significance tests",
        "",
        "- Two-sided Wilcoxon signed-rank test on per-image differences (A − B), "
        "`python -m src.stats`.",
        "- Holm correction over all tests of one dataset (p Holm). Comparisons and metrics were "
        "fixed in `src/stats.py` before the tests were run.",
        "- Wins: images where A is better (higher PSNR/SSIM, lower LPIPS). Diffs are A − B.",
        "",
    ]
    fields = ["dataset", "comparison", "a", "b", "metric", "n", "mean_diff", "median_diff"]
    csv_rows = []
    for dataset, rows in results.items():
        lines += [
            f"## {dataset}",
            "",
            "| Comparison (A vs B) | Metric | Mean diff | Median diff | A better | p | p Holm |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            label = labels.get((r["a"], r["b"]), f"{r['a']} vs {r['b']}")
            mark = " **" if r["p_holm"] < 0.05 else ""
            lines.append(
                f"| {label} | {r['metric']} | {r['mean_diff']:+.3f} | {r['median_diff']:+.3f} | "
                f"{r['wins']}/{r['n']} | {_format_p(r['p'])} | {_format_p(r['p_holm'])}{mark} |"
            )
            csv_rows.append({"dataset": dataset, "comparison": label, **r})
        lines.append("")
    lines.append("** p Holm < 0.05.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out_dir / "significance.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*fields, "wins", "p", "p_holm"])
        writer.writeheader()
        writer.writerows({k: row[k] for k in writer.fieldnames} for row in csv_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    pairs = [(a, b) for _, a, b in COMPARISONS]
    results = {
        name: compare(path, pairs, METRICS)
        for name, path in DATASETS.items()
        if Path(path).exists()
    }
    write_report(results, Path(args.out_dir))
    for name, rows in results.items():
        print(f"{name}: {len(rows)} tests, {sum(r['p_holm'] < 0.05 for r in rows)} significant")


if __name__ == "__main__":
    main()
