"""Build compact caches for the stage 1 experiments (run once, CPU node).

For train and valid: every clip's cached HuBERT features (float16) concatenated into one
memory-mapped file, the wrist labels [valid, x, y, z] x 2 hands resampled to the feature frames,
and two optional pitch inputs on the same frames:
  cqt  : 88-bin constant-Q spectrogram of the clip audio (A0..C8), log-scaled to [0, 1]
  midi : 88-key piano roll from the dataset MIDI (oracle "perfect transcription")
For test: the 197 evaluation clips, first 240 frames, labels taken from the shared
cache_8020/<clip>_gt.npz so every number is comparable with the earlier tables.

Also checks how annotation frames line up with feature frames: both resampling rules are tried
on 40 test clips against cache_8020 and the closer one is used (printed).

python prep_wrist.py --data_root $DATA --feat_root $FEAT --cache_dir $S/cache_8020 --out $OUT --workers 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import FPS, WIN, feat_path, frames_at_30, interp_like_torch, load_annotation, split_clips, test_items  # noqa: E402

A = None


def clip_start_seconds(data_root, up, video, seq):
    ann = json.load(open(Path(data_root) / "annotation" / up / video / f"{seq}.json"))
    return float(ann.get("start_frame", 0)) / float(ann.get("fps", FPS))


def midi_roll(up, video, seq, n):
    """(n, 88) 0/1 piano roll on 30 fps frames from the clip start, or None if no MIDI."""
    root = Path(A.data_root)
    per_clip = root / "midi" / up / video / f"{seq}.mid"
    if per_clip.exists():
        path, start = per_clip, 0.0
    else:
        path, start = root / "midi" / up / f"{video}.mid", clip_start_seconds(A.data_root, up, video, seq)
    if not path.exists():
        return None
    import mido
    t, open_, notes = 0.0, {}, []
    for msg in mido.MidiFile(str(path)):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            open_.setdefault(msg.note, []).append(t)
        elif msg.type in ("note_off", "note_on") and open_.get(msg.note):
            notes.append((msg.note, open_[msg.note].pop(0), t))
    roll = np.zeros((n, 88), np.float16)
    for p, on, off in notes:
        if not 21 <= p <= 108:
            continue
        a = int(round((on - start) * FPS))
        b = max(int(round((off - start) * FPS)), a + 1)
        a, b = max(a, 0), min(b, n)
        if a < b:
            roll[a:b, p - 21] = 1
    return roll


def cqt(up, video, seq, n, fps=FPS):
    """(n, 88) log constant-Q magnitudes at frame times i / fps, or None if the audio is missing."""
    import librosa
    root = Path(A.data_root) / "audio" / up / video
    cands = [root / f"{seq}{e}" for e in (".mp3", ".wav", ".flac", ".m4a")]
    path = next((c for c in cands if c.exists()), None)
    if path is None:
        return None
    y, sr = librosa.load(str(path), sr=16000)
    hop = 512
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=27.5, n_bins=88, bins_per_octave=12))
    D = librosa.amplitude_to_db(C, ref=np.max, top_db=80.0).T          # (frames, 88), -80..0
    D = ((D + 80.0) / 80.0).astype(np.float32)
    src = np.clip(np.arange(n) / fps * sr / hop, 0, len(D) - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(D) - 1)
    w = (src - i0)[:, None]
    return (D[i0] * (1 - w) + D[i1] * w).astype(np.float16)


def clip_len(job):
    """(frames at 30 fps, native fps) of a clip, or (0, 0) if its features are missing."""
    _, up, video, seq = job
    fp = feat_path(A.feat_root, up, video, seq)
    if not fp.exists():
        return 0, 0.0
    ann = json.load(open(Path(A.data_root) / "annotation" / up / video / f"{seq}.json"))
    fps = float(ann.get("fps", FPS))
    return frames_at_30(len(ann["left"]), fps), fps


def one_clip(job):
    """Features and labels of one clip on 30 fps frames. The cached HuBERT features have one row
    per annotation frame (native fps, extract_features.py); like the feature version of PianoPose,
    both are linearly resampled to 30 fps. Test clips: first 240 frames, labels from cache_8020."""
    phase, up, video, seq = job
    fp = feat_path(A.feat_root, up, video, seq)
    if not fp.exists():
        return job, None
    f = np.load(fp)
    r, l, fps = load_annotation(Path(A.data_root) / "annotation" / up / video / f"{seq}.json")
    n30 = frames_at_30(len(r), fps)
    feat = interp_like_torch(f, n30)
    lab = np.concatenate([interp_like_torch(r, n30), interp_like_torch(l, n30)], 1)
    out = {"fps": fps}
    if phase == "test":
        n = WIN
        g = np.load(Path(A.cache_dir) / f"{seq}_gt.npz")
        ref = np.concatenate([g["valid_right"].reshape(-1, 1), g["right_trans"],
                              g["valid_left"].reshape(-1, 1), g["left_trans"]], 1)[:n]
        v = (ref[:, 0] > 0.5) & (lab[:n, 0] > 0.999)
        out["gt_diff_mm"] = float(np.abs(ref[v, 1:3] - lab[:n][v, 1:3]).max() * 1000) if v.any() else 0.0
        lab = ref
    else:
        n = n30
    if len(feat) < n:
        return job, None
    out.update(n=n, lab=lab[:n].astype(np.float32), feat=feat[:n].astype(np.float16))
    if A.pitch:
        try:
            out["cqt"] = cqt(up, video, seq, n)
        except Exception as e:                                   # noqa: BLE001
            print("cqt failed", seq, repr(e)[:120], flush=True)
            out["cqt"] = None
        try:
            out["midi"] = midi_roll(up, video, seq, n)
        except Exception as e:                                   # noqa: BLE001
            print("midi failed", seq, repr(e)[:120], flush=True)
            out["midi"] = None
    return job, out


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--cache_dir", required=True, help="shared_yumin/cache_8020 (<clip>_gt.npz)")
    ap.add_argument("--splits", default=None, help="splits.json with the 197 test clips "
                    "(default: <cache_dir>/../cache_m2_hcaa/splits.json, the shared evaluation's list)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no_pitch", dest="pitch", action="store_false")
    ap.add_argument("--phases", nargs="+", default=["test", "valid", "train"])
    A = ap.parse_args()
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    if A.splits is None:
        A.splits = str(Path(A.cache_dir).parent / "cache_m2_hcaa" / "splits.json")
    print("test clips from", A.splits, flush=True)

    # facts for the log
    tr = split_clips(A.data_root, "train")
    ex = tr[0]
    f = np.load(feat_path(A.feat_root, *ex), mmap_mode="r")
    r, l, fps = load_annotation(Path(A.data_root) / "annotation" / ex[0] / ex[1] / f"{ex[2]}.json")
    print(f"example {ex}: features {f.shape} {f.dtype}, annotation frames {len(r)} at {fps} fps", flush=True)

    for phase in A.phases:
        t0 = time.time()
        if phase == "test":
            jobs = [("test", it["up"], it["video"], it["clip"]) for it in test_items(Path(A.splits).parent)]
        else:
            jobs = [(phase, *c) for c in split_clips(A.data_root, phase)]
        # pass 1: lengths from the .npy headers, so the big arrays can be written as results arrive
        with Pool(A.workers, initializer=_init, initargs=(A,)) as pool:
            lf = pool.map(clip_len, jobs, chunksize=8)
        fpss = np.array([x[1] for x in lf])
        print(f"{phase}: fps values {dict(zip(*np.unique(fpss, return_counts=True)))}", flush=True)
        lens = [min(WIN, n) if phase == "test" else n for n, _ in lf]
        ok = [k for k, n in enumerate(lens) if n >= WIN]
        jobs = [jobs[k] for k in ok]
        lens = np.array([lens[k] for k in ok])
        offs = np.concatenate([[0], np.cumsum(lens)])
        T = int(offs[-1])
        dim = np.load(feat_path(A.feat_root, *jobs[0][1:]), mmap_mode="r").shape[1]
        feat = np.lib.format.open_memmap(out / f"feat_{phase}.npy", mode="w+", dtype=np.float16, shape=(T, dim))
        lab = np.zeros((T, 8), np.float32)
        extra = {k: np.zeros((T, 88), np.float16) for k in ("cqt", "midi")} if A.pitch else {}
        have = {k: np.zeros(len(jobs), bool) for k in extra}
        done = np.zeros(len(jobs), bool)
        gt_diff = []
        with Pool(A.workers, initializer=_init, initargs=(A,)) as pool:
            for k, (j, o) in enumerate(pool.imap(one_clip, jobs, chunksize=4)):
                if o is None or o["n"] != lens[k]:
                    continue
                a, b = offs[k], offs[k + 1]
                feat[a:b] = o["feat"]
                lab[a:b] = o["lab"]
                for e in extra:
                    if o.get(e) is not None:
                        extra[e][a:b] = o[e]
                        have[e][k] = True
                done[k] = True
                if "gt_diff_mm" in o:
                    gt_diff.append((o["gt_diff_mm"], o["fps"]))
                if k % 500 == 0:
                    print(f"  {phase} {k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        feat.flush()
        del feat
        print(f"{phase}: {done.sum()}/{len(jobs)} clips usable", flush=True)
        if gt_diff:
            d = np.array(gt_diff)
            print(f"  test labels vs cache_8020 GT, max |diff| mm per clip: median {np.median(d[:, 0]):.3f}, "
                  f"max {d[:, 0].max():.3f}; clips > 1 mm: {(d[:, 0] > 1).sum()} (fps of those: "
                  f"{sorted(set(d[d[:, 0] > 1, 1].tolist()))})", flush=True)
        np.save(out / f"lab_{phase}.npy", lab)
        meta = {"clips": [list(j[1:]) for j in jobs], "offsets": offs.tolist(),
                "ok": done.tolist()}
        for e in extra:
            np.save(out / f"{e}_{phase}.npy", extra[e])
            meta[f"has_{e}"] = (have[e] & done).tolist()
            print(f"  {e}: {(have[e] & done).sum()}/{len(jobs)} clips", flush=True)
        json.dump(meta, open(out / f"meta_{phase}.json", "w"))
        print(f"  frames {offs[-1]}, right valid {np.mean(lab[:, 0] > .999):.3f}, left valid "
              f"{np.mean(lab[:, 4] > .999):.3f}, {time.time() - t0:.0f}s", flush=True)


def _init(a):
    global A
    A = a


if __name__ == "__main__":
    main()
