"""Why does predict.py's wrist CHECK disagree with the December cache_8020?  (a few clips, CPU or GPU)

Prints, for the first --n clips of the 197-clip list:
  * library versions,
  * ground truth: our dataset slice vs cache_8020/<clip>_gt.npz   (clip / time alignment),
  * December caches among themselves: cache_8020 vs cache_ft_real right_trans (same frozen predictor),
  * wrist guide per axis (x, y, z in mm): ours (batched, mask on) vs ours (batch 1, upstream code path)
    vs cache_8020 vs our A1 output (preds/pre_on/seed0),
  * the processor's output shape / mean / std for batch 1 and batch 2 (normalisation path).
python diag_check.py --s2c_dir $S2C --pretrained_dir $PRE --data_root $DATA --clips_json $CLIPS \
    --cache /scratch/.../shared_yumin/cache_8020 --cache2 /scratch/.../shared_yumin/cache_ft_real --ours $OUT/preds/pre_on/seed0
"""
import argparse
import json
import os

import numpy as np
import torch

import s2c_common as C


def axis_mm(a, b):
    d = np.abs(a - b) * 1000
    return 'x %.2f  y %.2f  z %.2f (mean) | max %.2f' % (*d.mean(0), d.max())


def main():
    p = argparse.ArgumentParser()
    for k in ('s2c_dir', 'pretrained_dir', 'data_root', 'clips_json', 'cache'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--cache2', default=None)
    p.add_argument('--ours', default=None)
    p.add_argument('--n', type=int, default=4)
    p.add_argument('--batch_test', type=int, default=0,
                   help='N>0: also compare batched (B=N) vs batch-1 wrist guides with TF32 off and on, per axis')
    a = p.parse_args()
    import transformers
    print('torch', torch.__version__, 'transformers', transformers.__version__, 'device', C.DEV,
          'USE_HUB_KERNELS', os.environ.get('USE_HUB_KERNELS'))
    dl, dr, args, _ = C.load_pretrained(a.s2c_dir, a.pretrained_dir)
    dl.eval(); dr.eval()
    PianoPose = C.import_s2c(a.s2c_dir)[0]
    ds = PianoPose(args=C.dataset_args(args, a.data_root, False), phase='test')
    idx = {seq: i for i, (_, _, seq) in enumerate(ds.file_list)}
    want = [c['clip'] for c in json.load(open(a.clips_json))['test']][:a.n]
    scale = np.array(C.S2C_SCALE)
    posi = dl.piano2posi if False else dr.piano2posi        # right-hand predictor
    batch_audio = []
    for clip in want:
        b, _ = ds.__getitem__(idx[clip], True)
        audio = torch.as_tensor(b['audio']).float().to(C.DEV)
        batch_audio.append(audio)
        print(f'\n== {clip}')
        g = np.load(os.path.join(a.cache, clip + '_gt.npz'))
        rp = np.asarray(b['right'])
        print('  GT vs cache gt: trans max |d| %.4f mm, pose max |d| %.5f rad, valid equal %s, frames %d vs %d' % (
            1000 * np.abs(rp[:, 1:4] - g['right_trans']).max(), np.abs(rp[:, 4:] - g['right_pose']).max(),
            bool((rp[:, 0] == g['valid_right']).all()), len(rp), len(g['right_trans'])))
        cached = np.load(os.path.join(a.cache, clip + '_s2c.npz'))['right_trans']
        if a.cache2 and os.path.exists(os.path.join(a.cache2, clip + '_s2c.npz')):
            c2 = np.load(os.path.join(a.cache2, clip + '_s2c.npz'))['right_trans']
            print('  cache_8020 vs cache2 wrist:', axis_mm(cached, c2))
        with torch.no_grad():
            hook = C.SingletonMask([posi], 'upstream')                       # batch 1 -> upstream mask path
            g1 = posi(audio[None], 240).float().cpu().numpy()[0] * scale
            hook.remove()
            hook = C.SingletonMask([posi], 'off')
            g0 = posi(audio[None], 240).float().cpu().numpy()[0] * scale
            hook.remove()
        print('  ours batch-1 (mask on, upstream path) vs cache_8020:', axis_mm(g1, cached))
        print('  ours batch-1 mask OFF               vs cache_8020:', axis_mm(g0, cached))
        print('  GT wrist vs cache_8020 (valid frames): ', axis_mm(rp[rp[:, 0] > .5, 1:4], cached[rp[:, 0] > .5]))
        print('  GT wrist vs ours mask on (valid frames):', axis_mm(rp[rp[:, 0] > .5, 1:4], g1[rp[:, 0] > .5]))
        if a.ours:
            o = np.load(os.path.join(a.ours, clip + '_s2c.npz'))['right_trans']
            print('  ours batch-1 vs A1 file (batched):', axis_mm(g1, o))
        print('  value ranges  cache z [%.3f, %.3f]  ours z [%.3f, %.3f]  GT z [%.3f, %.3f] (m)' % (
            cached[:, 2].min(), cached[:, 2].max(), g1[:, 2].min(), g1[:, 2].max(), rp[:, 3].min(), rp[:, 3].max()))
    if a.batch_test:
        clips = want_all = [c['clip'] for c in json.load(open(a.clips_json))['test']][:a.batch_test]
        auds = torch.stack([torch.as_tensor(ds.__getitem__(idx[c], True)[0]['audio']).float() for c in clips]).to(C.DEV)
        cached = np.stack([np.load(os.path.join(a.cache, c + '_s2c.npz'))['right_trans'] for c in clips])
        hook = C.SingletonMask([posi], 'on')
        for tf32 in (False, True):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
            with torch.no_grad():
                gb = torch.cat([posi(auds[i:i + 16], 240) for i in range(0, len(clips), 16)]).float().cpu().numpy() * scale
                g1 = torch.cat([posi(auds[i:i + 1], 240) for i in range(len(clips))]).float().cpu().numpy() * scale
            f = lambda x, y: axis_mm(x.reshape(-1, 3), y.reshape(-1, 3))
            print(f'\nTF32 {tf32}: batched(16) vs batch-1: {f(gb, g1)}')
            print(f'TF32 {tf32}: batch-1 vs cache_8020:   {f(g1, cached)}')
            print(f'TF32 {tf32}: batched vs cache_8020:   {f(gb, cached)}')
        hook.remove()
    with torch.no_grad():
        x1 = posi.processor(batch_audio[0][None], sampling_rate=16000, return_tensors='pt', padding='longest').input_values
        x2 = posi.processor(torch.stack(batch_audio[:2]), sampling_rate=16000, return_tensors='pt', padding='longest').input_values
    print('\nprocessor batch1 shape', tuple(x1.shape), 'mean %.4f std %.4f' % (x1.mean(), x1.std()),
          '| batch2 shape', tuple(x2.shape), 'per-row std', [round(float(r.std()), 4) for r in x2.reshape(-1, x2.shape[-1])])
    print('raw audio std', [round(float(x.std()), 4) for x in batch_audio[:2]])


if __name__ == '__main__':
    main()
