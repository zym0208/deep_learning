"""Patch S2C train_diffusion.py so ft_real can run in 1-hour gpu_a100_debug pieces.

Adds:
  --time_limit_min M   stop after M minutes, write resume.pt (models + Adam states + iteration + best)
  --max_val_batches N  validate on at most N batches (full diffusion sampling is slow)
  --train_vel_w / --train_acc_w   velocity/acceleration training-loss weights (were hard-coded 0)
--continue_train resumes from resume.pt when it exists (else old behaviour).
Writes DONE in the run folder when the last iteration is reached.
Usage: python patch_resume.py path/to/train_diffusion.py
"""
import sys, re

p = sys.argv[1]
s = open(p, encoding='utf8', newline='').read()
if '--time_limit_min' in s:
    print('already patched'); sys.exit(0)

def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n >= 1, 'pattern not found: ' + old[:70]
    s = s.replace(old, new, count)

# 1) imports
rep('import argparse\n', 'import argparse\nimport time\n')

# 2) new arguments (after --save_every_n_iteration)
m = re.search(r'\n(\s*)parser\.add_argument\("--save_every_n_iteration".*\n', s)
assert m, 'save_every_n_iteration arg not found'
ind = m.group(1)
extra = (f'{ind}parser.add_argument("--time_limit_min", type=float, default=0, help="stop and write resume.pt after this many minutes (0 = off)")\n'
         f'{ind}parser.add_argument("--max_val_batches", type=int, default=0, help="validate on at most N batches (0 = all)")\n'
         f'{ind}parser.add_argument("--train_vel_w", type=float, default=0.)\n'
         f'{ind}parser.add_argument("--train_acc_w", type=float, default=0.)\n')
s = s[:m.end()] + extra + s[m.end():]

# 3) loss weights from args
s, n = re.subn(r'train_acceLoss_weight\s*=\s*0\s*,', 'train_acceLoss_weight = args.train_acc_w,', s)
assert n == 2, f'acc weight sites: {n}'
s, n = re.subn(r'train_velLoss_weight\s*=\s*0\s*,', 'train_velLoss_weight = args.train_vel_w,', s)
assert n == 2, f'vel weight sites: {n}'

# 4) old continue_train only when there is no resume.pt
rep('    if args.continue_train:\n',
    "    resume_path = os.path.join(out_dire, 'resume.pt')\n"
    "    if args.continue_train and not os.path.exists(resume_path):\n")

# 5) load resume.pt after the optimizers exist (before DataParallel wrapping)
rep('    optimizer_right = optim.Adam(diffusion_right.parameters(), lr=args.lr)\n',
    '    optimizer_right = optim.Adam(diffusion_right.parameters(), lr=args.lr)\n'
    '    resume_best, resume_last = None, (None, None)\n'
    '    if args.continue_train and os.path.exists(resume_path):\n'
    '        rs = torch.load(resume_path, map_location="cpu", weights_only=False)\n'
    '        diffusion_left.load_state_dict(rs["left"]); diffusion_right.load_state_dict(rs["right"])\n'
    '        optimizer_left.load_state_dict(rs["opt_left"]); optimizer_right.load_state_dict(rs["opt_right"])\n'
    '        start_iter = rs["iteration"] + 1\n'
    '        resume_best, resume_last = rs["best_score"], rs["last_ckpt"]\n'
    '        print("Resumed from resume.pt at iteration", rs["iteration"], "best", resume_best)\n'
    '        del rs\n')

# 6) keep best score / last best-checkpoint paths across pieces
rep('    last_checkpoint_path_left = None\n    last_checkpoint_path_right = None\n    best_score = 999999\n',
    '    last_checkpoint_path_left, last_checkpoint_path_right = resume_last\n'
    '    best_score = resume_best if resume_best is not None else 999999\n'
    '    t_start = time.time()\n'
    '    stopped = False\n')

# 7) time limit check at the top of every iteration
m = re.search(r'\n(\s*)for iteration in pbar:\n', s)
assert m
ind = m.group(1) + '    '
check = (f'{ind}if args.time_limit_min > 0 and time.time() - t_start > args.time_limit_min * 60 and iteration > start_iter:\n'
         f'{ind}    tmp = resume_path + ".tmp"\n'
         f'{ind}    torch.save({{"left": diffusion_left.module.state_dict(), "right": diffusion_right.module.state_dict(),\n'
         f'{ind}                "opt_left": optimizer_left.state_dict(), "opt_right": optimizer_right.state_dict(),\n'
         f'{ind}                "iteration": iteration - 1, "best_score": best_score,\n'
         f'{ind}                "last_ckpt": (last_checkpoint_path_left, last_checkpoint_path_right)}}, tmp)\n'
         f'{ind}    os.replace(tmp, resume_path)\n'
         f'{ind}    print("Time limit reached: saved resume.pt at iteration", iteration - 1, flush=True)\n'
         f'{ind}    stopped = True\n'
         f'{ind}    break\n')
s = s[:m.end()] + check + s[m.end():]

# 8) limit validation batches
m = re.search(r'\n(\s*)for v_idx, batch in enumerate\(valid_loader\):\n', s)
assert m
ind = m.group(1) + '    '
s = s[:m.end()] + f'{ind}if args.max_val_batches and v_idx >= args.max_val_batches:\n{ind}    break\n' + s[m.end():]

# 9) DONE marker after the loop (end of main, before __main__)
rep('\n\nif __name__ == "__main__":',
    "\n    if not stopped and iteration == args.iterations - 1:\n"
    "        open(os.path.join(out_dire, 'DONE'), 'w').write('done\\n')\n"
    "        if os.path.exists(resume_path):\n"
    "            os.remove(resume_path)\n"
    '\n\nif __name__ == "__main__":')

open(p, 'w', encoding='utf8', newline='').write(s)
print('patched OK')
