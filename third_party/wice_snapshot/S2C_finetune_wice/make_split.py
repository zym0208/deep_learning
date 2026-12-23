"""Make a leakage-free 80/20 split for the DL project.

Only the official PianoMotion10M *test* videos are used: the pretrained S2C and
PianoMotion10M-baseline checkpoints were trained on the official *train* split,
so none of these videos were seen during pretraining.
The split is by video (no video appears in two splits).

  our test  = 20% of the videos
  our train = 80% of the videos, of which 10% is kept as validation

A new data root is created that links to the same annotation/audio/midi folders,
so the original dataset is not changed. Use it with --data_root.

Usage:
  python3 make_split.py --src /scratch/leuven/395/vsc39592/pianomotion \
                        --dst /scratch/leuven/395/vsc39592/pianomotion_8020
"""
import argparse, os, random

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--dst', required=True)
ap.add_argument('--test_frac', type=float, default=0.2)
ap.add_argument('--val_frac', type=float, default=0.1, help='fraction of the 80%% used for validation')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

lines = [l.strip() for l in open(os.path.join(a.src, 'test.txt')) if l.strip()]
lines = list(dict.fromkeys(lines))            # drop duplicate lines, keep order
random.Random(a.seed).shuffle(lines)

n_test = round(len(lines) * a.test_frac)
test, rest = lines[:n_test], lines[n_test:]
n_val = round(len(rest) * a.val_frac)
valid, train = rest[:n_val], rest[n_val:]

# safety checks: no video in two splits, nothing from the official train/valid split
vid = lambda l: l.split()[-1]
assert not ({vid(l) for l in train} & {vid(l) for l in test}), 'train/test overlap'
assert not ({vid(l) for l in valid} & {vid(l) for l in test}), 'valid/test overlap'
official_seen = set()
for f in ('train.txt', 'valid.txt'):
    p = os.path.join(a.src, f)
    if os.path.exists(p):
        official_seen |= {vid(l) for l in open(p) if l.strip()}
assert not ({vid(l) for l in lines} & official_seen), 'video also in official train/valid'

os.makedirs(a.dst, exist_ok=True)
for name in os.listdir(a.src):                  # link data folders (annotation, audio, midi, ...)
    s = os.path.join(a.src, name)
    d = os.path.join(a.dst, name)
    if os.path.isdir(s) and not os.path.exists(d):
        os.symlink(os.path.abspath(s), d)
for name, part in (('train.txt', train), ('valid.txt', valid), ('test.txt', test)):
    with open(os.path.join(a.dst, name), 'w') as f:
        f.write('\n'.join(part) + '\n')

print(f'videos: train {len(train)} | valid {len(valid)} | test {len(test)} (total {len(lines)})')
print('no overlap between splits, none of them in the official train/valid split')
print('new data root:', a.dst)
