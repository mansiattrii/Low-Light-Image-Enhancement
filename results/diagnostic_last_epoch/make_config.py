"""Build the config for the last-epoch diagnostic (see docs/run_log.md).

The prescribed reference-free selection (lowest validation N2N loss) picked epoch 1 for all
denoisers. This evaluates the last checkpoints (checkpoints/*/last.pth: epoch 100 for E2/E3,
epoch 78 for the interrupted E4) next to Zero-DCE
and the bilateral baseline, writing to results/diagnostic_last_epoch/ so the main results are
untouched. Nothing is retrained and no hyperparameter is changed.

Run from the repository root:
    python results/diagnostic_last_epoch/make_config.py
    python -m src.evaluate --config results/diagnostic_last_epoch/config_diagnostic.yaml
"""

from pathlib import Path

import torch
import yaml

OUT = Path("results/diagnostic_last_epoch")

config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8-sig"))
config["paths"]["results_dir"] = str(OUT).replace("\\", "/")
variants = config["evaluation"]["zerodce_variants"]
keep = {
    "zerodce_bilateral": variants["zerodce_bilateral"],
    "zerodcepp_s4": variants["zerodcepp_s4"],
}
for name, run in [
    ("zerodce_n2n_nogain", "noise_aware_nogain"),
    ("zerodce_noise_aware", "noise_aware"),
    ("zerodcepp_noise_aware", "noise_aware_pp"),
]:
    v = dict(variants[name])
    v["denoiser"] = f"checkpoints/{run}/last.pth"
    epoch = torch.load(v["denoiser"], map_location="cpu", weights_only=True)["epoch"]
    v["settings"] = v["settings"] + f" [last.pth = epoch {epoch} of 100; diagnostic]"
    v.pop("run_dir", None)
    keep[f"{name}_last"] = v
config["evaluation"]["zerodce_variants"] = keep
config["evaluation"]["zerodce_run_dir"] = ""

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "config_diagnostic.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
)
print(f"wrote {OUT / 'config_diagnostic.yaml'}")
