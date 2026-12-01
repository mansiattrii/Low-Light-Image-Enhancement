"""Check whether LOL-v2 test images duplicate LOL-v1 images (training/validation/test).

Exact duplicates: identical decoded pixels of the low-light inputs. Same scene: correlation
above 0.98 between normalised 32x24 thumbnails of the normal-light references. Usage:

    python scripts/check_overlap.py
"""

import glob
import hashlib
from pathlib import Path

import cv2
import numpy as np


def _thumb(path: str) -> np.ndarray:
    image = cv2.resize(cv2.imread(path).astype(np.float32), (32, 24), interpolation=cv2.INTER_AREA)
    return ((image - image.mean()) / (image.std() + 1e-6)).ravel()


def _md5(path: str) -> str:
    return hashlib.md5(cv2.imread(path).tobytes()).hexdigest()


def main() -> None:
    val = set(Path("data/splits/val.txt").read_text().split())
    lol_low = {_md5(f): f for f in glob.glob("data/LOL/*/low/*.png")}
    lol_high = sorted(glob.glob("data/LOL/*/high/*.png"))
    thumbs = np.array([_thumb(f) for f in lol_high])
    for subset in ("Real_captured", "Synthetic"):
        lows = sorted(glob.glob(f"data/LOL-v2/{subset}/Test/Low/*.png"))
        highs = sorted(glob.glob(f"data/LOL-v2/{subset}/Test/Normal/*.png"))
        if not lows:
            continue
        exact = [lol_low[h] for h in map(_md5, lows) if h in lol_low]
        in_val = sum("our485" in f and Path(f).name in val for f in exact)
        in_eval = sum("eval15" in f for f in exact)
        corr = np.array([_thumb(f) for f in highs]) @ thumbs.T / thumbs.shape[1]
        same_scene = int((corr.max(axis=1) > 0.98).sum())
        print(
            f"LOL-v2 {subset} test ({len(lows)} images): {len(exact)} inputs identical to LOL-v1 "
            f"(our485 train {len(exact) - in_val - in_eval}, validation {in_val}, "
            f"eval15 {in_eval}); {same_scene} references match a LOL-v1 scene (corr > 0.98)"
        )


if __name__ == "__main__":
    main()
