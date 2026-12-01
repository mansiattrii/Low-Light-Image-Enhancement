import csv
from pathlib import Path

import numpy as np
import pytest

from src.stats import compare, holm, paired_test


def test_holm_adjusts_in_step_down_order() -> None:
    # Sorted: 0.01 x 3 = 0.03; 0.03 x 2 = 0.06; 0.04 x 1 = 0.04 -> raised to 0.06 (monotone).
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1


def test_paired_test_detects_consistent_improvement() -> None:
    rng = np.random.default_rng(0)
    b = rng.normal(17, 3, 15)
    a = b + 0.5 + rng.normal(0, 0.05, 15)
    r = paired_test(a, b, higher_is_better=True)
    assert r["n"] == 15 and r["wins"] == 15
    assert r["mean_diff"] == pytest.approx(0.5, abs=0.05)
    assert r["p"] < 0.001


def test_paired_test_counts_wins_for_lower_is_better() -> None:
    b = np.linspace(0.3, 0.4, 10)
    r = paired_test(b - 0.1, b, higher_is_better=False)
    assert r["wins"] == 10 and r["mean_diff"] == pytest.approx(-0.1)


def test_paired_test_identical_inputs_give_p_one() -> None:
    x = np.linspace(0, 1, 12)
    r = paired_test(x, x.copy(), higher_is_better=True)
    assert r["p"] == 1.0 and r["wins"] == 0


def test_compare_aligns_images_by_name(tmp_path: Path) -> None:
    path = tmp_path / "per_image.csv"
    rows = []
    for i in range(8):
        rows.append({"method": "a", "image": f"{i}.png", "psnr": 20 + i, "lpips": 0.2})
    # Method b listed in reverse order: values must be matched by image name, not row order.
    for i in reversed(range(8)):
        rows.append({"method": "b", "image": f"{i}.png", "psnr": 19 + i, "lpips": 0.3})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "image", "psnr", "lpips"])
        writer.writeheader()
        writer.writerows(rows)
    out = compare(path, [("a", "b")], ["psnr", "lpips"])
    by_metric = {r["metric"]: r for r in out}
    assert by_metric["psnr"]["mean_diff"] == pytest.approx(1.0)
    assert by_metric["psnr"]["wins"] == 8
    assert by_metric["lpips"]["wins"] == 8  # lower LPIPS is better
    assert all("p_holm" in r for r in out)


def test_compare_skips_missing_methods(tmp_path: Path) -> None:
    path = tmp_path / "per_image.csv"
    path.write_text("method,image,psnr\na,1.png,20\nb,1.png,19\n", encoding="utf-8")
    assert compare(path, [("a", "missing")], ["psnr"]) == []
