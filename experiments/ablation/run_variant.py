"""Run a PianoMotion10M script (train_diffusion.py, eval.py, cache_predictions_m2.py) with a
different denoising U-Net, without editing the PianoMotion10M code.

Run from the PianoMotion10M folder (so `models.` and `datasets.` import):
    python /path/to/deep_learning/model2/run_variant.py --variant hcaa train_diffusion.py \
        --experiment_name m2_hcaa ...same arguments as the baseline...
    python /path/to/deep_learning/model2/run_variant.py --variant hcaa cache_predictions_m2.py \
        --exp_path logs/m2_hcaa ...

--variant baseline runs the script with the original U-Net.

For train_diffusion.py it also fixes resuming (--continue_train), so a run can be split into
1-hour gpu_a100_debug jobs: the official script loads the newest checkpoint but restarts the loop
at iteration 0, so later checkpoints are numbered from 0 again and a later resume can pick an
older file. Here the loop continues from the iteration in the checkpoint name, and
--continue_train is ignored when the folder has no checkpoint yet (same job script for every piece). The variant is also written to
<logdir>/<experiment_name>/variant.txt when training, so it is clear which U-Net a log folder holds.
"""
import argparse
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["baseline", "selfattn"]


RESUME_PATCHES = [
    ("    if args.continue_train:\n",
     "    args.continue_train = args.continue_train and any('ckpt' in i for i in os.listdir(out_dire))\n"
     "    if args.continue_train:\n"),
    ("    pbar = tqdm(range(args.iterations))\n",
     "    start_iter = int(model_path.split('iter=')[1].split('-')[0]) + 1 if args.continue_train else 0\n"
     "    print('start at iteration', start_iter)\n"
     "    pbar = tqdm(range(start_iter, args.iterations))\n"),
]


def patch_resume(src):
    """Apply RESUME_PATCHES to PianoMotion10M's train_diffusion.py source; fail loudly if the
    script does not look as expected (so a changed copy is not silently left unpatched)."""
    if "range(start_iter" in src:          # already fixed (e.g. Parnia's m2f version)
        return src
    for old, new in RESUME_PATCHES:
        if src.count(old) != 1:
            raise RuntimeError(f"train_diffusion.py: expected exactly one {old.strip()!r}; patch by hand")
        src = src.replace(old, new)
    return src


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("script")
    a, rest = ap.parse_known_args()

    sys.path.insert(0, os.getcwd())          # PianoMotion10M: models/, datasets/
    sys.path.insert(1, HERE)                 # hcaa_unet.py
    import models.denoise_diffusion as dd
    if a.variant == "selfattn":
        from hcaa_unet import Unet1D_HCAA
        dd.Unet1D = Unet1D_HCAA

    name = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--experiment_name"), None)
    logdir = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--logdir"), "logs")
    if name and os.path.basename(a.script) == "train_diffusion.py":
        os.makedirs(os.path.join(logdir, name), exist_ok=True)
        with open(os.path.join(logdir, name, "variant.txt"), "w") as f:
            f.write(a.variant + "\n")

    sys.argv = [a.script] + rest
    if os.path.basename(a.script) == "train_diffusion.py":
        src = patch_resume(open(a.script).read())
        exec(compile(src, a.script, "exec"), {"__name__": "__main__", "__file__": a.script})
    else:
        runpy.run_path(a.script, run_name="__main__")


if __name__ == "__main__":
    main()
