"""Model 2 (PianoMotion10M, one model for both hands) -> same npz cache format as S2C's
cache_predictions.py, so eval_metrics.py / keypress_eval.py work unchanged.
Model building copied from PianoMotion10M eval.py. Run from $VSC_DATA/PianoMotion10M on a GPU node:
  python cache_predictions_m2.py --exp_path logs/m2f_diff \
      --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 --mode test --n_clips 197 \
      --out $VSC_DATA/S2C/cache_m2
Predictions are saved as <clip>_s2c.npz (same name as S2C, so the eval scripts need no change).
"""
import argparse, copy, json, os, time
import numpy as np, torch
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, 'weights_only': False})
from datasets.PianoPose import PianoPose
from models.piano2posi import Piano2Posi
from models.denoise_diffusion import GaussianDiffusion1D_piano2pose, Unet1D

p = argparse.ArgumentParser()
p.add_argument('--exp_path', default='logs/m2f_diff')
p.add_argument('--data_root', required=True)
p.add_argument('--mode', default='test')
p.add_argument('--n_clips', type=int, default=197)
p.add_argument('--out', default='cache_m2')
p.add_argument('--ckpt', default=None, help='checkpoint file name; default = highest iteration')
a = p.parse_args()
torch.manual_seed(0)

args = argparse.Namespace(**json.load(open(a.exp_path + '/args.txt')))
args.preload, args.data_root, args.up_list, args.is_random = False, a.data_root, [], False
ds = PianoPose(args=args, phase=a.mode)

ap = argparse.Namespace(**json.load(open(a.exp_path + '/args_posi.txt')))
ap.hidden_type = getattr(args, 'hidden_type', 'audio_f')
piano2posi = Piano2Posi(ap)
ht = getattr(args, 'hidden_type', 'audio_f')
wav = 768 if 'base' in ap.wav2vec_path else 1024
cond_dim = {'audio_f': wav, 'hidden_f': getattr(ap, 'feature_dim', 0),
            'both': getattr(ap, 'feature_dim', 0) + wav}.get(ht, wav)
unet = Unet1D(dim=args.unet_dim, dim_mults=(1, 2, 4, 8), channels=args.bs_dim,
              remap_noise=getattr(args, 'remap_noise', True), condition=True,
              guide=args.xyz_guide, guide_dim=6 if args.xyz_guide else 0, condition_dim=cond_dim,
              encoder_type=getattr(args, 'encoder_type', 'none'), num_layer=getattr(args, 'num_layer', None))
model = GaussianDiffusion1D_piano2pose(unet, piano2posi, seq_length=args.train_sec * 30,
                                       timesteps=args.timesteps, objective='pred_v')
ck = a.ckpt or sorted([f for f in os.listdir(a.exp_path) if f.endswith('.ckpt') and 'iter=' in f],
                      key=lambda x: int(x.split('iter=')[1].split('-')[0]))[-1]
print('load from:', ck, flush=True)
model.load_state_dict(torch.load(os.path.join(a.exp_path, ck), map_location='cpu')['state_dict'])
model.to('cuda').eval()

scale = torch.tensor([1.5, 1.5, 25]).cuda()
half = args.bs_dim // 2
os.makedirs(a.out, exist_ok=True)
f = lambda x: x.float().cpu().numpy()
done, seen = [], set()
with torch.no_grad():
    for i, (up, vid, seq) in enumerate(ds.file_list):
        if len(done) == a.n_clips:
            break
        if vid in seen:
            continue
        try:
            t0 = time.time()
            batch, _ = ds.__getitem__(i, True)
            # eval mode returns the whole sequence: keep the first train_sec seconds
            T = args.train_sec * 30
            au = batch['audio']
            if batch['right'].shape[0] < T or (au.ndim == 1 and len(au) < args.train_sec * 16000) or \
                    (au.ndim == 2 and au.shape[0] < T):
                print('skip (too short):', seq); continue
            batch['right'], batch['left'] = batch['right'][:T], batch['left'][:T]
            batch['audio'] = au[:T] if au.ndim == 2 else au[:args.train_sec * 16000]
            for k in batch:
                batch[k] = torch.as_tensor(batch[k]).cuda().unsqueeze(0)
            audio, rp, lp = batch['audio'], batch['right'], batch['left']
            pose_hat, guide = model.sample(audio, T, 1)
            pose, guide = pose_hat.permute(0, 2, 1)[0], guide.permute(0, 2, 1)[0]
            np.savez(f'{a.out}/{seq}_s2c.npz', right_pose=f(pose[:, :half] * np.pi),
                     left_pose=f(pose[:, half:] * np.pi), right_trans=f(guide[:, :3] * scale),
                     left_trans=f(guide[:, 3:] * scale), fps=30)
            np.savez(f'{a.out}/{seq}_gt.npz', right_pose=f(rp[0, :, 4:]), left_pose=f(lp[0, :, 4:]),
                     right_trans=f(rp[0, :, 1:4]), left_trans=f(lp[0, :, 1:4]),
                     valid_right=f(rp[0, :, 0]), valid_left=f(lp[0, :, 0]), fps=30)
            seen.add(vid)
            done.append({'clip': seq, 'up': up, 'video': vid, 'frames': [0, args.train_sec * 30]})
            print(f'[{len(done)}/{a.n_clips}] {seq} done in {time.time() - t0:.1f}s', flush=True)
        except Exception as e:
            print('skip (error):', seq, repr(e)[:200], flush=True)

json.dump({'test': done, 'note': f'Model 2 ({a.exp_path}, {ck}), first {args.train_sec} s, one clip per video'},
          open(f'{a.out}/splits.json', 'w'), indent=1)
print('saved', len(done), 'clips to', a.out)
