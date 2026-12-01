"""Run a PianoMotion10M script (train_diffusion.py, eval.py, cache_predictions_m2.py) with a
different denoising U-Net, without editing the PianoMotion10M code.

Run from the PianoMotion10M folder (so `models.` and `datasets.` import):
    python /path/to/deep_learning/model2/run_variant.py --variant hcaa train_diffusion.py \
        --experiment_name m2_hcaa ...same arguments as the baseline...
    python /path/to/deep_learning/model2/run_variant.py --variant hcaa cache_predictions_m2.py \
        --exp_path logs/m2_hcaa ...

--variant baseline runs the script unchanged. The variant is also written to
<logdir>/<experiment_name>/variant.txt when training, so it is clear which U-Net a log folder holds.
"""
import argparse
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["baseline", "hcaa"]


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("script")
    a, rest = ap.parse_known_args()

    sys.path.insert(0, os.getcwd())          # PianoMotion10M: models/, datasets/
    sys.path.insert(1, HERE)                 # hcaa_unet.py
    import models.denoise_diffusion as dd
    if a.variant == "hcaa":
        from hcaa_unet import Unet1D_HCAA
        dd.Unet1D = Unet1D_HCAA

    name = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--experiment_name"), None)
    logdir = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--logdir"), "logs")
    if name and os.path.basename(a.script) == "train_diffusion.py":
        os.makedirs(os.path.join(logdir, name), exist_ok=True)
        with open(os.path.join(logdir, name, "variant.txt"), "w") as f:
            f.write(a.variant + "\n")

    sys.argv = [a.script] + rest
    runpy.run_path(a.script, run_name="__main__")


if __name__ == "__main__":
    main()
