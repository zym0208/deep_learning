"""Shared helpers for the S2C fine-tuning experiments.

Everything here wraps the upstream S2C code (third_party/S2C or the team's cluster copy)
without editing it:
  * load the released dual-hand diffusion model (piano2pose-{left,right}.ckpt),
  * pick evaluation clips exactly like s2c_tools/cache_predictions.py
    (first 8 s, one clip per video, PianoPose shuffle with seed 2014),
  * control the "singleton" attention mask that upstream applies only when batch size == 1,
  * a batched ancestral sampler with one random stream per clip, so a clip receives the
    same noise whatever batch it is in and whichever model is evaluated
    (common random numbers -> paired comparisons have less sampling noise),
  * numpy metrics identical to parnia/eval_metrics.py (geodesic joint angle, wrist error).
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

S2C_SCALE = (1.5, 1.5, 25.0)        # upstream position scale (guide * scale = metres)
DEV = os.environ.get('S2C_DEVICE', 'cuda')   # 'cpu' only for smoke tests
# Audio normalisation before HuBERT. Upstream passes the whole (B, L) batch to Wav2Vec2Processor,
# which treats it as ONE sample and normalises mean/variance over the entire batch: a clip's
# features then depend on the other clips in its batch (batch 1 at inference = per clip).
# 'sample' (default) normalises every clip on its own = upstream batch-1 inference for any batch size;
# 'batch' keeps the upstream behaviour.
AUDIO_NORM = os.environ.get('S2C_AUDIO_NORM', 'sample')


class PerClipProcessor:
    """Drop-in for Piano2Posi.processor: zero-mean unit-variance per clip (same formula and epsilon as
    Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm), returned as (1, B, L) like the upstream call."""

    def __init__(self, orig):
        self.orig = orig
        fe = getattr(orig, 'feature_extractor', orig)
        self.do_normalize = getattr(fe, 'do_normalize', True)

    def __call__(self, audio, sampling_rate=16000, return_tensors='pt', padding='longest', **kw):
        x = torch.as_tensor(audio).float()
        if x.dim() == 1:
            x = x[None]
        if self.do_normalize:
            x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-7)
        return argparse.Namespace(input_values=x[None])


def set_audio_norm(posi, mode=None):
    mode = mode or AUDIO_NORM
    assert mode in ('sample', 'batch'), mode
    if mode == 'sample' and not isinstance(posi.processor, PerClipProcessor):
        posi.processor = PerClipProcessor(posi.processor)
    elif mode == 'batch' and isinstance(posi.processor, PerClipProcessor):
        posi.processor = posi.processor.orig


# ----------------------------------------------------------------------------- import S2C
def import_s2c(s2c_dir):
    """Put the S2C checkout first on sys.path and import its modules.

    The checkout needs datasets/__init__.py and models/__init__.py (apply_s2c_fixes.sh),
    otherwise the HuggingFace `datasets` package shadows S2C's datasets/ folder."""
    s2c_dir = os.path.abspath(s2c_dir)
    for sub in ('datasets', 'models'):
        if not os.path.exists(os.path.join(s2c_dir, sub, '__init__.py')):
            raise SystemExit(f'{s2c_dir}/{sub}/__init__.py missing: run s2c_tools/apply_s2c_fixes.sh '
                             f'in the S2C checkout (or touch the file)')
    if s2c_dir not in sys.path:
        sys.path.insert(0, s2c_dir)
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{**k, 'weights_only': False})
    # newer transformers: HuBERT needs eager attention for S2C's custom forward
    import models.wav2vec as w2v
    for cls_name in ('HubertModel', 'Wav2Vec2Model'):
        cls = getattr(w2v, cls_name, None)
        if cls is None or getattr(cls, '_eager_patched', False):
            continue
        orig = cls.from_pretrained.__func__

        def from_pretrained(c, *a, _orig=orig, **k):
            k.setdefault('attn_implementation', 'eager')
            try:
                return _orig(c, *a, **k)
            except TypeError:
                k.pop('attn_implementation')
                return _orig(c, *a, **k)
        cls.from_pretrained = classmethod(from_pretrained)
        cls._eager_patched = True
    from datasets.PianoPose import PianoPose
    from models.piano2posi import Piano2Posi
    from models.denoise_diffusion import GaussianDiffusion1D_piano2pose, Unet1D
    return PianoPose, Piano2Posi, GaussianDiffusion1D_piano2pose, Unet1D


def read_args(path):
    return argparse.Namespace(**json.load(open(path)))


def load_pretrained(s2c_dir, pretrained_dir, device=None, posi_dir=None):
    """Released S2C dual-hand diffusion model -> (diff_left, diff_right, args, args_posi).

    Mirrors s2c_tools/cache_predictions.py.  The piano2pose checkpoints embed their own
    copy of the position predictor (piano2posi.*); `posi_dir` optionally replaces it with
    piano2posi-{left,right}.ckpt files (e.g. a fine-tuned wrist predictor)."""
    PianoPose, Piano2Posi, Diffusion, Unet1D = import_s2c(s2c_dir)
    args = read_args(os.path.join(pretrained_dir, 'args.txt'))
    ap = read_args(os.path.join(pretrained_dir, 'args_posi.txt'))
    ap.hidden_type = getattr(args, 'hidden_type', 'audio_f')
    if not os.path.exists(ap.wav2vec_path) and os.path.exists(os.path.join(s2c_dir, ap.wav2vec_path)):
        ap.wav2vec_path = os.path.join(s2c_dir, ap.wav2vec_path)
    cond_dim = 768 if 'base' in ap.wav2vec_path else 1024

    def build(posi):
        unet = Unet1D(dim=args.unet_dim, dim_mults=(1, 2, 4, 8), channels=args.bs_dim // 2,
                      remap_noise=getattr(args, 'remap_noise', True), condition=True,
                      guide=args.xyz_guide, guide_dim=6 if args.xyz_guide else 0,
                      condition_dim=cond_dim, encoder_type=getattr(args, 'encoder_type', 'none'),
                      num_layer=getattr(args, 'num_layer', None), feature_fusion=args.fusion)
        return Diffusion(unet, posi, seq_length=args.train_sec * 30, timesteps=args.timesteps,
                         objective=getattr(args, 'obj', 'pred_v'),
                         train_acceLoss_weight=0, train_velLoss_weight=0)

    posi = Piano2Posi(ap)
    device = device or DEV
    diffs = {'left': build(posi), 'right': build(copy.deepcopy(posi))}
    for side, d in diffs.items():
        sd = torch.load(os.path.join(pretrained_dir, f'piano2pose-{side}.ckpt'), map_location='cpu')['state_dict']
        d.load_state_dict(sd)
        if posi_dir:
            load_posi(d.piano2posi, posi_dir, side)
        set_audio_norm(d.piano2posi)
        d.to(device)
    return diffs['left'], diffs['right'], args, ap


def load_posi(posi, posi_dir, side):
    """Load a position predictor: our fine-tuned format (posi_ft.pt) or upstream ckpts."""
    ft = os.path.join(posi_dir, 'posi_ft.pt')
    if os.path.exists(ft):
        sd = torch.load(ft, map_location='cpu')[side]
        missing, unexpected = posi.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith('audio_encoder_cont.') for k in missing), missing[:5]
        return
    names = sorted(f for f in os.listdir(posi_dir) if f.endswith('.ckpt') and side in f)
    posi.load_state_dict(torch.load(os.path.join(posi_dir, names[-1]), map_location='cpu')['state_dict'])


def load_unet_weights(diff_left, diff_right, ckpt_path):
    """Overwrite U-Net weights from a finetune.py checkpoint (only the tuned tensors are stored)."""
    ck = torch.load(ckpt_path, map_location='cpu')
    for side, d in (('left', diff_left), ('right', diff_right)):
        own = d.model.state_dict()
        for k, v in ck[side].items():
            assert k in own, k
            own[k].copy_(v)
    return ck


# ----------------------------------------------------------------------------- clips
def dataset_args(args, data_root, is_random):
    a = copy.copy(args)
    a.preload, a.data_root, a.up_list, a.is_random = False, data_root, [], is_random
    if not hasattr(a, 'return_beta'):
        a.return_beta = False
    return a


def select_clips(ds, n_clips=None, train_sec=8, verbose=False):
    """One clip per video in PianoPose's shuffled order, skipping clips shorter than train_sec.
    Same rule as s2c_tools/cache_predictions.py -> reproduces the 197 test clips."""
    out, seen = [], set()
    for i, (up, vid, seq) in enumerate(ds.file_list):
        if n_clips is not None and len(out) == n_clips:
            break
        if vid in seen:
            continue
        try:
            batch, _ = ds.__getitem__(i, True)
        except Exception as e:                      # same as cache_predictions: skip broken clips
            if verbose:
                print('skip (error):', seq, repr(e)[:120])
            continue
        if len(batch['audio']) < train_sec * 16000 or batch['right'].shape[0] != train_sec * 30:
            if verbose:
                print('skip (too short):', seq)
            continue
        seen.add(vid)
        out.append(dict(index=i, clip=seq, up=up, video=vid,
                        audio=np.asarray(batch['audio'], np.float32),
                        right=np.asarray(batch['right'], np.float32),
                        left=np.asarray(batch['left'], np.float32)))
    return out


def stack(clips, key, device):
    return torch.as_tensor(np.stack([c[key] for c in clips])).to(device)


# ----------------------------------------------------------------------------- mask control
class SingletonMask:
    """Upstream S2C builds a causal ALiBi target mask for its condition transformers
    (Piano2Posi and the U-Net's audio encoder) ONLY when the batch size is 1
    (models/piano2posi.py forward, models/denoise_diffusion.py Unet1D.set_xcond).
    Released models were trained with batch 8/16 -> without the mask; inference with
    batch 1 -> with it.  mode:
      'on'       always apply the mask (= upstream batch-1 inference, used for all December numbers)
      'off'      never apply it (= the condition the weights were trained in)
      'upstream' leave upstream behaviour (depends on batch size)."""

    def __init__(self, modules, mode):
        assert mode in ('on', 'off', 'upstream'), mode
        self.handles = []
        if mode == 'upstream':
            return
        for owner in modules:
            dec = getattr(owner, 'transformer_decoder', None)
            if dec is None:
                continue
            self.handles.append(dec.register_forward_pre_hook(self._hook(owner, mode), with_kwargs=True))

    @staticmethod
    def _hook(owner, mode):
        def hook(module, args, kwargs):
            if mode == 'off':
                kwargs['tgt_mask'] = None
            else:
                tgt = args[0] if args else kwargs['tgt']
                b, t = tgt.shape[0], tgt.shape[1]
                m = owner.biased_mask1[:, :t, :t].to(device=tgt.device, dtype=tgt.dtype)
                kwargs['tgt_mask'] = m.repeat(b, 1, 1)          # (B*heads, T, T), batch-major
            return args, kwargs
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def mask_modules(diff_left, diff_right):
    return [diff_left.piano2posi, diff_right.piano2posi, diff_left.model, diff_right.model]


# ----------------------------------------------------------------------------- conditioning
@torch.no_grad()
def guides_and_conds(diff_left, diff_right, audio, n_frames=240, chunk=16):
    """Position predictor outputs (guides) and HuBERT features (conds), posi in eval mode."""
    outs = []
    for d in (diff_left, diff_right):
        was = d.piano2posi.training
        d.piano2posi.eval()
        gs, cs = [], []
        for i in range(0, audio.shape[0], chunk):
            g, c = d.piano2posi(audio[i:i + chunk], n_frames, return_hidden=True)
            gs.append(g)
            cs.append(c)
        d.piano2posi.train(was)
        outs += [torch.cat(gs), torch.cat(cs)]
    return outs        # guide_l, cond_l, guide_r, cond_r  (B, N, 3) / (B, N, 1024)


# ----------------------------------------------------------------------------- sampler
@torch.no_grad()
def sample_pair(diff_left, diff_right, guide_l, cond_l, guide_r, cond_r, seeds, clip_denoised=True):
    """Upstream p_sample_loop (1000 ancestral steps, shared initial noise for both hands,
    separate per-step noise), but every clip draws from its own generator seeded by `seeds`.
    Returns pose_left, pose_right as (B, 48, N) in upstream units (radians / pi)."""
    device = guide_l.device
    g_l = torch.cat([guide_l, guide_r], 2).permute(0, 2, 1)
    g_r = torch.cat([guide_r, guide_l], 2).permute(0, 2, 1)
    c_l, c_r = cond_l.permute(0, 2, 1), cond_r.permute(0, 2, 1)
    b, ch, n = guide_l.shape[0], diff_left.channels, diff_left.seq_length
    gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]

    def randn():
        return torch.stack([torch.randn(ch, n, generator=g, device=device) for g in gens])

    x_l = randn()
    x_r = x_l.clone()
    diff_left.model.set_xcond(c_l)
    diff_right.model.set_xcond(c_r)
    for t in reversed(range(diff_left.num_timesteps)):
        bt = torch.full((b,), t, device=device, dtype=torch.long)
        m_l, _, lv_l, _, m_r, _, lv_r, _ = diff_left.p_mean_variance(
            x_l, x_r, bt, None, None, c_l, g_l, c_r, g_r, diff_right.model, clip_denoised)
        if t > 0:
            n_l, n_r = randn(), randn()
            x_l = m_l + (0.5 * lv_l).exp() * n_l
            x_r = m_r + (0.5 * lv_r).exp() * n_r
        else:
            x_l, x_r = m_l, m_r
    return x_l, x_r


def clip_seed(seed, clip_name):
    """Stable per-clip seed (independent of batch order)."""
    import zlib
    return (zlib.crc32(clip_name.encode()) + 1000003 * int(seed)) % (2 ** 31)


# ----------------------------------------------------------------------------- metrics
def rodrigues(aa):
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-8)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    K = np.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(aa.shape[:-1] + (3, 3))
    th = theta[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def geodesic_deg(aa_pred, aa_gt):
    R = np.swapaxes(rodrigues(aa_pred), -1, -2) @ rodrigues(aa_gt)
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def clip_metrics(pred_pose, gt_pose, pred_trans, gt_trans, valid):
    """One hand, one clip. pose (T,48) radians, trans (T,3) metres, valid (T,) bool.
    Returns dict or None when there is no valid frame. Same definitions as eval_metrics.py."""
    valid = valid.astype(bool)
    if valid.sum() == 0:
        return None
    T = len(valid)
    ang = geodesic_deg(pred_pose.reshape(T, 16, 3)[valid], gt_pose.reshape(T, 16, 3)[valid])
    d = (pred_trans - gt_trans)[valid]
    return dict(frames=int(valid.sum()), rot_all_deg=float(ang.mean()), rot_fingers_deg=float(ang[:, 1:].mean()),
                wrist_xy_cm=float(np.linalg.norm(d[:, :2], axis=-1).mean() * 100),
                wrist_3d_cm=float(np.linalg.norm(d, axis=-1).mean() * 100))


def weighted_summary(rows, keys=('rot_all_deg', 'rot_fingers_deg', 'wrist_xy_cm')):
    rows = [r for r in rows if r is not None]
    w = np.array([r['frames'] for r in rows], float)
    return {k: float(np.average([r[k] for r in rows], weights=w)) for k in keys} | {'clips': len(rows), 'frames': int(w.sum())}
