"""Second feature folder for stage 2 with a CQT stage 1 (see posi_cqt.py): every clip's cached
HuBERT rows (one per annotation frame) with the 88-bin CQT of the same frame times appended,
float16 (N, 856), same <up>/<video>/<seq>.npy layout. The CQT is computed exactly as in
prep_wrist.py (whole-clip normalisation), only at the clip's native frame times.

python make_feat_cqt.py --data_root $DATA --feat_root $FEAT --out $OUT/feat_cqt --workers 34
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep_wrist  # noqa: E402
from common import FPS, feat_path, split_clips  # noqa: E402


def one(job):
    up, video, seq = job
    out = Path(A.out) / up / video / f"{seq}.npy"
    if out.exists():
        return "skip"
    fp = feat_path(A.feat_root, up, video, seq)
    if not fp.exists():
        return "nofeat"
    f = np.load(fp)
    ann = json.load(open(Path(A.data_root) / "annotation" / up / video / f"{seq}.json"))
    c = prep_wrist.cqt(up, video, seq, len(f), float(ann.get("fps", FPS)))
    if c is None:
        return "noaudio"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.concatenate([f.astype(np.float16), c.astype(np.float16)], 1))
    return "ok"


def init(a):
    global A
    A = a
    prep_wrist.A = a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = [c for ph in ("train", "valid", "test") for c in split_clips(a.data_root, ph)]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        res = pool.map(one, jobs, chunksize=8)
    print({k: res.count(k) for k in set(res)}, f"{time.time() - t0:.0f}s", flush=True)
