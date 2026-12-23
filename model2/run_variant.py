"""Run a PianoMotion10M script (train_diffusion.py, eval.py, cache_predictions_m2.py) with a
different denoising U-Net, without editing the PianoMotion10M code.

Run from the PianoMotion10M folder (so `models.` and `datasets.` import):
    python /path/to/deep_learning/model2/run_variant.py --variant gated --seed 1 train_diffusion.py \
        --experiment_name m2_gated_s1 ...same arguments as the baseline...
    python /path/to/deep_learning/model2/run_variant.py --variant gated --no_singleton_mask \
        cache_predictions_m2.py --exp_path logs/m2_gated_s1 --ckpt final_state.pt ...

Variants (see two_stream_unet.py): baseline (original single U-Net), self, cross, gated, s2cdiff.
The December names still work: hcaa = cross, selfattn = self.

Options handled here (removed before the script sees its arguments):
  --seed N              seeds python, numpy and torch before the script starts (DataLoader workers
                        derive their seeds from torch's). Written to variant.txt.
  --no_singleton_mask   the denoiser's condition transformer applies a periodic causal mask ONLY
                        when the batch size is 1 (Unet1D.set_xcond), i.e. at test time but never in
                        training (batch 8). This makes inference use the training-time behaviour.
  --check_patch         apply the train_diffusion.py patches, print what was patched, and exit
                        (run once on the login node before submitting).

Patches applied to train_diffusion.py (each fails loudly if the script does not look as expected):
  * resume: the official loop restarts at iteration 0 after --continue_train; here it continues
    from the iteration in the checkpoint name (skipped when the script already does this).
  * save last/final: the official script keeps ONLY the checkpoint with the best validation loss,
    and that validation loss comes from a few randomly-sampled batches, so "best" is noisy and
    differs between runs (Self picked step 8000, HCAA 14000). This also writes
    <run>/last_state.pt at every validation and <run>/final_state.pt at the last iteration, so all
    runs can be compared at the same, pre-chosen step. The names contain no "ckpt", so the
    resume logic and the best-checkpoint glob are unaffected.
"""
import argparse
import os
import random
import re
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ALIASES = {"hcaa": "cross", "selfattn": "self"}
VARIANTS = ["baseline", "self", "cross", "gated", "s2cdiff", *ALIASES]

RESUME_PATCHES = [
    ("    if args.continue_train:\n",
     "    args.continue_train = args.continue_train and any('ckpt' in i for i in os.listdir(out_dire))\n"
     "    if args.continue_train:\n"),
    ("    pbar = tqdm(range(args.iterations))\n",
     "    start_iter = int(model_path.split('iter=')[1].split('-')[0]) + 1 if args.continue_train else 0\n"
     "    print('start at iteration', start_iter)\n"
     "    pbar = tqdm(range(start_iter, args.iterations))\n"),
]

SAVE_RE = re.compile(r"^(?P<ind>[ \t]*)if iteration % args\.save_every_n_iteration == 0", re.M)
SAVE_BLOCK = (
    "{ind}_m = diffusion.module if hasattr(diffusion, 'module') else diffusion\n"
    "{ind}_st = {{'state_dict': _m.state_dict(), 'hyper_parameters': args, 'iteration': iteration,\n"
    "{ind}       'val_loss': float(np.mean(losss))}}\n"
    "{ind}torch.save(_st, out_dire + '/last_state.pt')\n"
    "{ind}if iteration == args.iterations - 1:\n"
    "{ind}    torch.save(_st, out_dire + '/final_state.pt')\n"
    "{ind}try:\n"
    "{ind}    import two_stream_unet as _tsu\n"
    "{ind}    _rep = _tsu.fusion_report(_m.model)\n"
    "{ind}    if _rep: print('fusion', iteration, _rep, flush=True)\n"
    "{ind}except Exception as _e:\n"
    "{ind}    print('fusion report failed', repr(_e))\n"
    "{ind}del _st\n"
)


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


def patch_save_last(src):
    """Insert the last/final state save just before the best-checkpoint save (inside validation)."""
    if "last_state.pt" in src:
        return src
    hits = list(SAVE_RE.finditer(src))
    if len(hits) != 1:
        raise RuntimeError(f"train_diffusion.py: expected one 'if iteration % args.save_every_n_iteration"
                           f" == 0', found {len(hits)}; patch by hand")
    for name in ("diffusion", "out_dire", "losss"):
        if not re.search(rf"\b{name}\b", src):
            raise RuntimeError(f"train_diffusion.py: no variable {name!r}; patch by hand")
    m = hits[0]
    return src[:m.start()] + SAVE_BLOCK.format(ind=m.group("ind")) + src[m.start():]


def patch_train(src):
    return patch_save_last(patch_resume(src))


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def drop_singleton_mask(dd):
    """Make Unet1D.set_xcond behave as in training (no tgt_mask) for batch size 1 as well."""
    orig = dd.Unet1D.set_xcond

    def set_xcond(self, x_cond):
        if getattr(self, "encoder_type", None) == "transformer" and x_cond.shape[0] == 1:
            # duplicate the batch: same maths as training, no mask; keep the first copy
            orig(self, x_cond.repeat(2, 1, 1))
            self.x_cond = self.x_cond[:1]
        else:
            orig(self, x_cond)
    dd.Unet1D.set_xcond = set_xcond


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no_singleton_mask", action="store_true")
    ap.add_argument("--check_patch", action="store_true")
    ap.add_argument("script")
    a, rest = ap.parse_known_args()
    variant = ALIASES.get(a.variant, a.variant)
    is_train = os.path.basename(a.script) == "train_diffusion.py"

    if a.check_patch:
        src = patch_train(open(a.script).read())
        compile(src, a.script, "exec")
        print("patched OK: resume", "range(start_iter" in src, "| save last/final", "last_state.pt" in src)
        return

    sys.path.insert(0, os.getcwd())          # PianoMotion10M: models/, datasets/
    sys.path.insert(1, HERE)                 # two_stream_unet.py
    import models.denoise_diffusion as dd
    if a.no_singleton_mask:
        drop_singleton_mask(dd)              # before subclassing, so the variants inherit it
    if variant != "baseline":
        from two_stream_unet import make_unet
        dd.Unet1D = make_unet(variant)
    if a.seed is not None:
        seed_everything(a.seed)

    name = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--experiment_name"), None)
    logdir = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--logdir"), "logs")
    if name and is_train:
        os.makedirs(os.path.join(logdir, name), exist_ok=True)
        with open(os.path.join(logdir, name, "variant.txt"), "w") as f:
            f.write(variant + "\n" + (f"seed {a.seed}\n" if a.seed is not None else ""))

    sys.argv = [a.script] + rest
    if is_train:
        src = patch_train(open(a.script).read())
        exec(compile(src, a.script, "exec"), {"__name__": "__main__", "__file__": a.script})
    else:
        runpy.run_path(a.script, run_name="__main__")


if __name__ == "__main__":
    main()
