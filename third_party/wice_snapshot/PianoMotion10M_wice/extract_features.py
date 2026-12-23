"""Run the frozen HuBERT once over every annotated sequence and save its features, so training
never has to run HuBERT again (Juha's suggestion). Same preprocessing as Piano2Posi.forward:
Wav2Vec2FeatureExtractor -> HubertModel(frame_num) -> last_hidden_state, one vector per pose frame.
Run from $VSC_DATA/PianoMotion10M on a GPU node:
  python extract_features.py --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 \
      --wav2vec_path checkpoints/hubert-base-ls960 --out /scratch/leuven/395/vsc39592/pm_feats_hubert_base
Output: <out>/<up>/<video>/<seq>.npy, float16, shape (frames, 768). Re-running skips files already done.
"""
import argparse, json, os, time
import numpy as np, torch, librosa
from transformers import Wav2Vec2FeatureExtractor
from models.wav2vec import HubertModel

p = argparse.ArgumentParser()
p.add_argument('--data_root', required=True)
p.add_argument('--wav2vec_path', default='checkpoints/hubert-base-ls960')
p.add_argument('--out', required=True)
p.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
a = p.parse_args()

processor = Wav2Vec2FeatureExtractor.from_pretrained(a.wav2vec_path)
enc = HubertModel.from_pretrained(a.wav2vec_path, attn_implementation='eager').cuda().eval()

seqs = []
for split in a.splits:
    for line in open(os.path.join(a.data_root, split + '.txt')):
        if not line.strip():
            continue
        up, vid = line.split()
        for j in sorted(os.listdir(os.path.join(a.data_root, 'annotation', up, vid))):
            seqs.append((up, vid, os.path.splitext(j)[0]))
print(len(seqs), 'sequences', flush=True)

t0, done, skipped, failed = time.time(), 0, 0, 0
with torch.no_grad():
    for i, (up, vid, seq) in enumerate(seqs):
        out = os.path.join(a.out, up, vid, seq + '.npy')
        if os.path.exists(out):
            skipped += 1
            continue
        try:
            ann = json.load(open(os.path.join(a.data_root, 'annotation', up, vid, seq + '.json')))
            frame_num = len(ann['left'])
            audio, _ = librosa.load(os.path.join(a.data_root, 'audio', up, vid, seq + '.mp3'), sr=16000)
            x = processor(audio, sampling_rate=16000, return_tensors='pt', padding='longest').input_values.cuda()
            h = enc(x, frame_num=frame_num).last_hidden_state[0]          # (frame_num, 768)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.save(out, h.half().cpu().numpy())
            done += 1
        except Exception as e:
            failed += 1
            print('FAILED', up, vid, seq, repr(e)[:200], flush=True)
        if (i + 1) % 200 == 0:
            print(f'[{i + 1}/{len(seqs)}] done {done}, skipped {skipped}, failed {failed}, '
                  f'{time.time() - t0:.0f}s', flush=True)
print(f'finished: done {done}, skipped {skipped}, failed {failed}, {time.time() - t0:.0f}s')
