"""Tiny fake PianoMotion10M layout for CPU smoke tests of the wrist scripts.
python make_fake_data.py /tmp/fake   -> /tmp/fake/{data,feat,cache}
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
data, feat, cache = root / "data", root / "feat", root / "cache"
items = []
for phase, nv in (("train", 4), ("valid", 2), ("test", 3)):
    lines = []
    for v in range(nv):
        up, vid = "up0", f"{phase}V{v}"
        lines.append(f"{up} {vid}")
        for s in range(2):
            seq = f"{vid}_seq_{s:04d}"
            n = 300
            t = np.arange(n) / 30
            x = 0.05 * np.sin(t * (1 + v)) + 0.1
            right = np.zeros((n, 61)); left = np.zeros((n, 61))
            right[:, 0] = 1; left[:, 0] = 1
            right[:, 1] = x; right[:, 2] = 0.02 * np.cos(t); right[:, 3] = 2.0
            left[:, 1] = -x; left[:, 2] = 0.01; left[:, 3] = 2.0
            right[100:110, 0] = 0; right[100:110, 1:4] = 0
            d = data / "annotation" / up / vid
            d.mkdir(parents=True, exist_ok=True)
            json.dump({"right": right.tolist(), "left": left.tolist(), "fps": 30, "adjust": [0, 0.01, 0.1],
                       "start_frame": 0}, open(d / f"{seq}.json", "w"))
            f = feat / up / vid
            f.mkdir(parents=True, exist_ok=True)
            F = rng.normal(size=(n, 768)).astype(np.float32)
            F[:, 0] = x * 10
            np.save(f / f"{seq}.npy", F)
            if phase == "test" and s == 0:
                cache.mkdir(parents=True, exist_ok=True)
                r = right.copy(); l = left.copy()
                r[:, 2:4] += [0.01, 0.1]; l[:, 2:4] += [0.01, 0.1]
                np.savez(cache / f"{seq}_gt.npz", right_trans=r[:240, 1:4], left_trans=l[:240, 1:4],
                         valid_right=r[:240, 0], valid_left=l[:240, 0],
                         right_pose=np.zeros((240, 48)), left_pose=np.zeros((240, 48)), fps=30)
                np.savez(cache / f"{seq}_s2c.npz", right_trans=r[:240, 1:4] * 0.9, left_trans=l[:240, 1:4],
                         right_pose=np.zeros((240, 48)), left_pose=np.zeros((240, 48)), fps=30)
                items.append({"clip": seq, "up": up, "video": vid, "frames": [0, 240]})
        import mido
        mf = mido.MidiFile(); tr = mido.MidiTrack(); mf.tracks.append(tr)
        for k in range(40):
            tr.append(mido.Message("note_on", note=60 + (k * 5) % 24, velocity=80, time=240))
            tr.append(mido.Message("note_on", note=36 + (k * 3) % 12, velocity=80, time=0))
            tr.append(mido.Message("note_off", note=60 + (k * 5) % 24, velocity=0, time=240))
            tr.append(mido.Message("note_off", note=36 + (k * 3) % 12, velocity=0, time=0))
        (data / "midi" / up).mkdir(parents=True, exist_ok=True)
        mf.save(str(data / "midi" / up / f"{vid}.mid"))
    (data / f"{phase}.txt").write_text("\n".join(lines) + "\n")
json.dump({"test": items}, open(cache / "splits.json", "w"))
print("fake data in", root)
