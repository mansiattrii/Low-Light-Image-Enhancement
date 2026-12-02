import csv

import numpy as np

from src.figures import display_gain, load_per_image, metric_caption


def test_metric_caption_reads_psnr_ssim_lpips_from_per_image_csv(tmp_path):
    path = tmp_path / "per_image.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "image", "psnr", "ssim", "lpips"])
        writer.writeheader()
        row = {"method": "a", "image": "1.png", "psnr": 17.4, "ssim": 0.7666, "lpips": 0.1239}
        writer.writerow(row)
    rows = load_per_image(path)
    assert metric_caption(rows, "a", "1.png") == "17.40 dB / 0.767 / LPIPS 0.124"
    assert metric_caption(rows, "missing", "1.png") == ""


def test_display_gain_matches_reference_brightness():
    low = np.full((4, 4, 3), 0.05, dtype=np.float32)
    high = np.full((4, 4, 3), 0.4, dtype=np.float32)
    assert display_gain(low, high) == 8.0
    assert display_gain(np.zeros_like(low), high) == 1.0
