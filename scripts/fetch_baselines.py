"""Download the official SCI and RUAS checkpoints used as baselines into data/baselines/.

The files come from the authors' repositories at fixed commits and are checked by SHA-256.
They are not redistributed in this repository (RUAS has no licence file). Usage:

    python scripts/fetch_baselines.py
"""

import hashlib
import urllib.request
from pathlib import Path

FILES = {
    # SCI (CVPR 2022), MIT licence; medium.pt is the model trained mainly on LOL and LSRW.
    "sci_medium.pt": (
        "https://raw.githubusercontent.com/vis-opt-group/SCI/"
        "f6f88fd73cd614dbeee17d61a0dbde3678b7e183/CVPR/weights/medium.pt",
        "4ff1e7e66e8f18114f790e5085ca4c936f0858e329e7ad1cb65b8aa09a9c6916",
    ),
    # RUAS (CVPR 2021); lol.pt is the model trained on LOL.
    "ruas_lol.pt": (
        "https://raw.githubusercontent.com/KarelZhang/RUAS/"
        "f621bb19ceffbe27b2d9625bb806bc7cc60aea7b/ckpt/lol.pt",
        "f45a881a9b836fff4a3172481f28c9eb4d91bc4df54ec064092f39ce40abcdcd",
    ),
}


def main(out_dir: Path = Path("data/baselines")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in FILES.items():
        path = out_dir / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha256:
            path.unlink()
            raise RuntimeError(f"{name}: SHA-256 {digest} does not match {sha256}; removed")
        print(f"{path} OK")


if __name__ == "__main__":
    main()
