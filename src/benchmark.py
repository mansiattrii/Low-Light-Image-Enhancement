"""Cross-dataset evaluation: every method on datasets other than LOL eval15.

Nothing is tuned or trained on these datasets; classical parameters and model weights all
come from LOL, so the tables measure how well each method generalizes.

- Paired datasets (e.g. LOL-v2): the full table of ``src.evaluate`` (PSNR, SSIM, GT-mean,
  LPIPS, noise, time).
- Unpaired datasets (DICM, LIME, MEF, NPE: real photos without references): no-reference
  measures only (brightness, estimated noise and, with pyiqa installed, NIQE).

Usage:
    python -m src.benchmark --config config.yaml                    # every dataset found
    python -m src.benchmark --datasets lolv2_real dicm --no-lpips
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.config import load_config
from src.data import ImagePair, list_images, list_pairs_in_dirs, load_pair, read_image
from src.enhance import limit_size
from src.evaluate import LPIPS, Method, build_methods, evaluate_method, write_results
from src.metrics import noise_sigma


class NIQE:
    """NIQE (Mittal et al., 2013) through pyiqa; lower means more natural-looking.

    Optional: ``NIQE.create()`` returns None when pyiqa is not installed.
    """

    def __init__(self) -> None:
        import pyiqa

        self.metric = pyiqa.create_metric("niqe", device=torch.device("cpu"))

    @classmethod
    def create(cls) -> NIQE | None:
        try:
            return cls()
        except Exception as error:
            print(f"NIQE unavailable ({type(error).__name__}: {error}); skipping it")
            return None

    def __call__(self, image: np.ndarray) -> float:
        x = torch.from_numpy(np.clip(image, 0, 1).astype(np.float32)).permute(2, 0, 1)
        with torch.no_grad():
            return float(self.metric(x.unsqueeze(0)).item())


def available_datasets(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Configured datasets whose directories exist on disk."""
    found = {}
    for name, spec in config["benchmark"]["datasets"].items():
        dirs = [spec["low"], spec["high"]] if "low" in spec else [spec["images"]]
        if all(Path(d).is_dir() for d in dirs):
            found[name] = spec
        else:
            print(f"Skipping {name}: {', '.join(d for d in dirs if not Path(d).is_dir())} missing")
    return found


def evaluate_paired(
    name: str,
    spec: dict[str, Any],
    methods: list[Method],
    config: dict[str, Any],
    out_dir: Path,
    lpips: LPIPS | None,
) -> None:
    pairs: list[ImagePair] = list_pairs_in_dirs(spec["low"], spec["high"])
    images = [load_pair(p) for p in tqdm(pairs, desc=f"Loading {name}")]
    ecfg = config["evaluation"]
    results = [
        evaluate_method(m, images, ecfg["timing_warmup"], 1, lpips)
        for m in tqdm(methods, desc=f"Evaluating {name}")
    ]
    write_results(
        results,
        images,
        pairs,
        f"{spec.get('label', name)} (cross-dataset, nothing tuned on it)",
        out_dir,
        name,
        1,
        "python -m src.benchmark",
    )
    for r in results:
        print(f"{name:<16} {r.method.name:<28} PSNR {r.psnr.mean():6.2f}  SSIM {r.ssim.mean():.3f}")


def evaluate_unpaired(
    name: str,
    spec: dict[str, Any],
    methods: list[Method],
    config: dict[str, Any],
    out_dir: Path,
    niqe: NIQE | None,
) -> None:
    """No-reference scores of every method on a folder of real low-light photos."""
    max_side = config["benchmark"].get("max_side")
    paths = list_images(spec["images"])
    images = [limit_size(read_image(p), max_side) for p in tqdm(paths, desc=f"Loading {name}")]
    input_niqe = [niqe(x) for x in images] if niqe else None

    rows, per_image = [], []
    for method in tqdm(methods, desc=f"Evaluating {name}"):
        stats: dict[str, list[float]] = {"brightness": [], "noise": [], "niqe": [], "ms": []}
        for path, image in zip(paths, images, strict=True):
            start = time.perf_counter()
            output = np.clip(method.enhance(image), 0.0, 1.0)
            stats["ms"].append((time.perf_counter() - start) * 1000.0)
            stats["brightness"].append(float(output.mean()))
            stats["noise"].append(noise_sigma(output))
            if niqe:
                stats["niqe"].append(niqe(output))
            per_image.append(
                {
                    "method": method.name,
                    "image": path.name,
                    "brightness": f"{stats['brightness'][-1]:.4f}",
                    "noise_sigma": f"{stats['noise'][-1]:.3f}",
                    "niqe": f"{stats['niqe'][-1]:.4f}" if niqe else "",
                }
            )
        rows.append((method, {k: float(np.mean(v)) if v else None for k, v in stats.items()}))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}_per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)

    sizes = sorted({f"{x.shape[1]}x{x.shape[0]}" for x in images})
    lines = [
        f"# No-reference results on {spec.get('label', name)}",
        "",
        f"- Images: {len(images)} real low-light photos without references "
        f"(sizes {sizes[0]} to {sizes[-1]} after limiting the longer side to {max_side}).",
        "- Nothing was tuned or trained on these images (cross-dataset generalization).",
        "- Brightness: mean output intensity in [0, 1]. Noise σ: estimated noise in 8-bit levels "
        "(lower is smoother, but very low values mean lost texture). NIQE: naturalness, lower "
        "is better (– without pyiqa)."
        + (f" The inputs average NIQE {np.mean(input_niqe):.2f}." if input_niqe else ""),
        f"- Generated: {date.today().isoformat()} by `python -m src.benchmark`",
        "",
        "| Method | Settings | NIQE ↓ | Noise σ | Brightness | CPU ms / image |",
        "|---|---|---|---|---|---|",
    ]
    for method, s in rows:
        niqe_value = "–" if s["niqe"] is None else f"{s['niqe']:.2f}"
        lines.append(
            f"| {method.name} | {method.settings} | {niqe_value} | {s['noise']:.2f} "
            f"| {s['brightness']:.3f} | {s['ms']:.1f} |"
        )
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for method, s in rows:
        print(f"{name:<16} {method.name:<28} noise {s['noise']:5.2f}  NIQE {s['niqe']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate every method on other datasets.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--datasets", nargs="+", help="Dataset names (default: all found)")
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS on paired sets")
    parser.add_argument("--no-niqe", action="store_true", help="Skip NIQE on unpaired sets")
    args = parser.parse_args()

    config = load_config(args.config)
    datasets = available_datasets(config)
    if args.datasets:
        unknown = set(args.datasets) - set(config["benchmark"]["datasets"])
        if unknown:
            raise SystemExit(f"Unknown datasets: {sorted(unknown)}")
        datasets = {n: s for n, s in datasets.items() if n in args.datasets}
    if not datasets:
        raise SystemExit("No benchmark datasets found; see benchmark.datasets in config.yaml")

    out_dir = Path(config["benchmark"]["results_dir"])
    methods = [m for m in build_methods(config) if m.name != "input (no enhancement)"]
    paired = any("low" in s for s in datasets.values())
    unpaired = any("images" in s for s in datasets.values())
    lpips = LPIPS.create() if paired and not args.no_lpips else None
    niqe = NIQE.create() if unpaired and not args.no_niqe else None

    with torch.inference_mode():
        for name, spec in datasets.items():
            if "low" in spec:
                evaluate_paired(name, spec, methods, config, out_dir, lpips)
            else:
                evaluate_unpaired(name, spec, methods, config, out_dir, niqe)


if __name__ == "__main__":
    main()
