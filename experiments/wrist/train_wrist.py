"""Train one stage 1 (wrist position) model on the caches from prep_wrist.py, then predict the
197 test clips.

The default settings reproduce Model 2's original stage 1 (m2f_posi_tf4): 4 layers, batch 16,
AdamW lr 2e-5 constant, 10k iterations, L1 position + L1 velocity (velocity over all frames),
attention mask only at batch size 1. Each option changes one thing:
  --lr 2e-4 --sched cosine   learning rate / schedule
  --vel_mask 1                velocity loss only between two detected frames
  --amp_w W                   add W * |std(pred) - std(ref)| per window, hand and axis
  --loss l2                   squared error instead of L1
  --extra cqt|midi            add an 88-d pitch input (spectrogram from audio, or the MIDI roll)
  --no_audio                  drop HuBERT (only with --extra)
  --mask none|alibi|upstream  decoder attention mask in training and prediction

Outputs in --out: log.jsonl (train and valid curves), last.pt, config.json,
pred_test.npz (197 x 240 x 6, metres; predicted both with batch size 1 and with the mask off).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import SCALE, WIN, build_model, losses, wrist_metrics  # noqa: E402


class Split:
    def __init__(self, cache, phase, extra=None):
        c = Path(cache)
        self.meta = json.load(open(c / f"meta_{phase}.json"))
        self.feat = np.load(c / f"feat_{phase}.npy", mmap_mode="r")
        self.lab = np.load(c / f"lab_{phase}.npy")
        self.off = np.array(self.meta["offsets"])
        self.extra = np.load(c / f"{extra}_{phase}.npy", mmap_mode="r") if extra else None
        keep = np.array(self.meta.get("ok", [True] * (len(self.off) - 1)), bool)
        if extra:
            keep &= np.array(self.meta[f"has_{extra}"])
        keep &= (self.off[1:] - self.off[:-1]) >= WIN
        self.idx = np.flatnonzero(keep)

    def window(self, i, start):
        a = self.off[i] + start
        x = np.asarray(self.feat[a:a + WIN], dtype=np.float32)
        y = self.lab[a:a + WIN]
        e = np.asarray(self.extra[a:a + WIN], dtype=np.float32) if self.extra is not None else None
        return x, y, e

    def batch(self, rng, bs):
        xs, ys, es = [], [], []
        for i in rng.choice(self.idx, bs):
            n = self.off[i + 1] - self.off[i]
            x, y, e = self.window(i, int(rng.integers(0, n - WIN + 1)))
            xs.append(x); ys.append(y); es.append(e)
        return stack(xs, ys, es)


def stack(xs, ys, es):
    x = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.stack(ys)).clone()
    y[..., 1:4] /= torch.from_numpy(SCALE)
    y[..., 5:8] /= torch.from_numpy(SCALE)
    e = torch.from_numpy(np.stack(es)) if es[0] is not None else None
    return x, y, e


@torch.no_grad()
def predict(model, split, dev, mask=None, bs=1):
    """(n_clips, 240, 6) metres for the first 240 frames of each clip in split.idx."""
    model.eval()
    out = []
    ids = list(split.idx)
    for k in range(0, len(ids), bs):
        xs, ys, es = zip(*[split.window(i, 0) for i in ids[k:k + bs]])
        x, _, e = stack(xs, ys, es)
        p = model(x.to(dev), e.to(dev) if e is not None else None, mask=mask)
        out.append(p.float().cpu().numpy())
    model.train()
    p = np.concatenate(out)
    return p * np.concatenate([SCALE, SCALE])


def summarise(pred, split):
    rows = []
    for j, i in enumerate(split.idx):
        a = split.off[i]
        lab = split.lab[a:a + WIN]
        for h, (pc, lc) in enumerate(((slice(0, 3), 0), (slice(3, 6), 4))):
            m = wrist_metrics(pred[j, :, pc], lab[:, lc + 1:lc + 4], lab[:, lc] > 0.999)
            if m:
                m["hand"] = "right" if h == 0 else "left"
                rows.append(m)
    out = {}
    for hand in ("right", "left"):
        r = [x for x in rows if x["hand"] == hand]
        w = np.array([x["frames"] for x in r])
        out[hand] = {
            "xy_cm": float(np.average([x["xy_cm"] for x in r], weights=w)),
            "motion_cm": float(np.average([x["motion_cm"] for x in r], weights=w)),
            "std_x_ratio": float(np.mean([x["std_x_mm"] for x in r]) / np.mean([x["ref_std_x_mm"] for x in r])),
            "std_y_ratio": float(np.mean([x["std_y_mm"] for x in r]) / np.mean([x["ref_std_y_mm"] for x in r])),
            "corr_x": float(np.mean([x["corr_x"] for x in r])),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--sched", default="const", choices=["const", "cosine"])
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--wd", type=float, default=0.01)          # torch AdamW default, as upstream
    ap.add_argument("--loss", default="l1", choices=["l1", "l2"])
    ap.add_argument("--vel_mask", type=int, default=0)
    ap.add_argument("--w_vel", type=float, default=1.0)
    ap.add_argument("--amp_w", type=float, default=0.0)
    ap.add_argument("--extra", default=None, choices=[None, "cqt", "midi"])
    ap.add_argument("--no_audio", action="store_true")
    ap.add_argument("--mask", default="upstream", choices=["upstream", "none", "alibi"])
    ap.add_argument("--num_layer", type=int, default=4)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--load_posi", default=None,
                    help="start from a Piano2Posi checkpoint (with --iters 0: just evaluate it)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pred_test.npz").exists():
        print("already done:", out); return
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr, va, te = (Split(a.cache, p, a.extra) for p in ("train", "valid", "test"))
    cfg = dict(vars(a), in_dim=tr.feat.shape[1], feature_dim=512, max_seq_len=5000, period=30,
               extra_dim=88 if a.extra else 0)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    model = build_model(cfg).to(dev)
    if a.load_posi:
        sd = torch.load(a.load_posi, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        mine = model.state_dict()
        hit = {k: v for k, v in sd.items() if k in mine and v.shape == mine[k].shape}
        miss = [k for k in mine if k not in hit and not k.startswith("extra_map")]
        assert not miss, f"missing in {a.load_posi}: {miss[:5]}"
        model.load_state_dict(hit, strict=False)
        print(f"loaded {len(hit)} tensors from {a.load_posi}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    def lr_at(it):
        f = 1.0
        if a.warmup and it < a.warmup:
            f = (it + 1) / a.warmup
        elif a.sched == "cosine":
            f = 0.5 * (1 + math.cos(math.pi * (it - a.warmup) / max(1, a.iters - a.warmup)))
        return a.lr * f

    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    run = {}
    for it in range(a.iters):
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        x, y, e = tr.batch(rng, a.bs)
        x, y = x.to(dev), y.to(dev)
        e = e.to(dev) if e is not None else None
        p = model(x, e)
        L = losses(p, y[..., :4], y[..., 4:], cfg)
        opt.zero_grad()
        L["total"].backward()
        opt.step()
        for k, v in L.items():
            run[k] = run.get(k, 0.0) + float(v)
        if (it + 1) % 200 == 0:
            rec = {"it": it + 1, "lr": lr_at(it), "time": round(time.time() - t0, 1),
                   **{f"train_{k}": v / 200 for k, v in run.items()}}
            run = {}
            if (it + 1) % a.val_every == 0 or it + 1 == a.iters:
                model.eval()
                with torch.no_grad():
                    vl = {}
                    for k in range(0, len(va.idx), 32):
                        xs, ys, es = zip(*[va.window(i, 0) for i in va.idx[k:k + 32]])
                        vx, vy, ve = stack(xs, ys, es)
                        vp = model(vx.to(dev), ve.to(dev) if ve is not None else None)
                        for kk, v in losses(vp, vy[..., :4].to(dev), vy[..., 4:].to(dev),
                                            dict(cfg, vel_mask=0, amp_w=0, loss="l1")).items():
                            vl[kk] = vl.get(kk, []) + [float(v)]
                model.train()
                rec.update({f"val_{k}": float(np.mean(v)) for k, v in vl.items()})
                rec["val_metrics"] = summarise(predict(model, va, dev, mask="none", bs=32), va)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()

    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, out / "last.pt")
    clips = [te.meta["clips"][i][2] for i in te.idx]
    p_dep = predict(model, te, dev, mask=None, bs=1)        # as deployed (batch size 1)
    p_nom = predict(model, te, dev, mask="none", bs=1)      # mask off
    p_ali = predict(model, te, dev, mask="alibi", bs=1)     # mask on
    np.savez(out / "pred_test.npz", clips=np.array(clips), deployed=p_dep, nomask=p_nom, alibi=p_ali)
    s = {"deployed": summarise(p_dep, te), "nomask": summarise(p_nom, te), "alibi": summarise(p_ali, te)}
    json.dump(s, open(out / "test_summary.json", "w"), indent=1)
    print("TEST", json.dumps(s), flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
