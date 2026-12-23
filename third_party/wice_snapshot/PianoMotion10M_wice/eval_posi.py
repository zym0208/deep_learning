"""Decoder comparison for the position predictor (stage 1): same frozen HuBERT features,
different decoders. Scores every experiment on the first 8 s of each 8020 test video.
Run from $VSC_DATA/PianoMotion10M on a GPU node:
  python eval_posi.py --exps logs/m2f_posi_tf4 logs/m2f_posi_tf2 logs/m2f_posi_gru logs/m2f_posi_mlp \
      --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 --out $VSC_DATA/S2C/decoder_table.md
Metrics (valid frames only): wrist xy / 3D error of the right hand in cm (trans assumed in m),
both hands xy, and the jerk of the predicted right-wrist track (lower = smoother).
"""
import argparse, json, os
import numpy as np, torch
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, 'weights_only': False})
from datasets.PianoPose import PianoPose
from models.piano2posi import Piano2Posi

p = argparse.ArgumentParser()
p.add_argument('--exps', nargs='+', required=True)
p.add_argument('--data_root', required=True)
p.add_argument('--mode', default='test')
p.add_argument('--out', default='decoder_table.md')
a = p.parse_args()
scale = torch.tensor([1.5, 1.5, 25]).cuda()
NAMES = {'transformer': 'Transformer', 'gru': 'Bi-GRU', 'mlp': 'MLP (per frame)', 'mamba': 'Mamba'}

rows = []
for exp in a.exps:
    if not os.path.exists(os.path.join(exp, 'args.txt')):
        print('missing', exp); continue
    args = argparse.Namespace(**json.load(open(os.path.join(exp, 'args.txt'))))
    args.preload, args.data_root, args.up_list, args.is_random = False, a.data_root, [], False
    ckpts = [f for f in os.listdir(exp) if f.endswith('.ckpt')]
    if not ckpts:
        print('no checkpoint in', exp); continue
    ck = sorted(ckpts, key=lambda x: int(x.split('iter=')[1].split('-')[0]))[-1]
    val_loss = float(ck.split('val_loss=')[1][:-5])
    model = Piano2Posi(args)
    model.load_state_dict(torch.load(os.path.join(exp, ck), map_location='cpu')['state_dict'])
    model.cuda().eval()
    n_params = sum(q.numel() for n, q in model.named_parameters() if not n.startswith('audio_encoder_cont'))

    ds = PianoPose(args=args, phase=a.mode)
    T = args.train_sec * 30
    e_xy, e_3d, e_both, jerks, seen = [], [], [], [], set()
    with torch.no_grad():
        for i, (up, vid, seq) in enumerate(ds.file_list):
            if vid in seen:
                continue
            b = ds.__getitem__(i)
            au, rp, lp = b['audio'], b['right'], b['left']
            if rp.shape[0] < T or au.shape[0] < (T if au.ndim == 2 else args.train_sec * 16000):
                continue
            seen.add(vid)
            au = torch.as_tensor(au[:T] if au.ndim == 2 else au[:args.train_sec * 16000]).cuda().unsqueeze(0)
            rp, lp = rp[:T].cuda(), lp[:T].cuda()
            pred = model(au, T)[0] * scale.repeat(2)                      # (T, 6) right xyz, left xyz
            vr, vl = rp[:, 0] > 0.5, lp[:, 0] > 0.5
            if vr.sum() == 0:
                continue
            d = pred[:, :3] - rp[:, 1:4]
            e_xy.append(d[vr, :2].norm(dim=-1).mean().item() * 100)
            e_3d.append(d[vr].norm(dim=-1).mean().item() * 100)
            dl = pred[:, 3:] - lp[:, 1:4]
            both = torch.cat([d[vr, :2].norm(dim=-1), dl[vl, :2].norm(dim=-1)])
            e_both.append(both.mean().item() * 100)
            jerks.append((torch.diff(pred[:, :3], n=3, dim=0).norm(dim=-1).mean() * 30 ** 3).item())
    name = NAMES.get(args.encoder_type, args.encoder_type)
    if args.encoder_type in ('transformer', 'gru'):
        name += f' ({args.num_layer} layers)'
    rows.append((name, len(e_xy), n_params / 1e6, val_loss, np.mean(e_xy), np.mean(e_both), np.mean(e_3d), np.mean(jerks)))
    print(rows[-1], flush=True)

lines = ['| Decoder | Test videos | Trainable params (M) | Val loss | Right wrist xy cm | Both wrists xy cm '
         '| Right wrist 3D cm | Wrist jerk |', '|' + ' --- |' * 8]
for r in sorted(rows, key=lambda r: r[4]):
    lines.append(f'| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.4f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.1f} |')
lines.append('\nSame frozen HuBERT-base features for every row; first 8 s of each test video; lower is better.')
open(a.out, 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
