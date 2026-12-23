"""Patch PianoMotion10M for (1) a frozen HuBERT with pre-computed features and (2) extra
position-predictor decoders (GRU, MLP) for the decoder comparison.
Run once in $VSC_DATA/PianoMotion10M:   python3 patch_pm10m.py
All-or-nothing: if any edit does not match, nothing is written. Backups: <file>.orig
New options:
  train.py / train_diffusion.py   --feat_root <dir>   load HuBERT features from <dir>/<up>/<video>/<seq>.npy
                                  --freeze_audio      freeze HuBERT completely
  train.py                        --encoder_type gru | mlp   (besides transformer, mamba)
"""
import os, re, shutil, sys

edits = {}   # path -> new text
errors = []


def load(p):
    return edits.get(p) or open(p).read()


def sub(p, old, new, regex=False, count=1, tag=''):
    s = load(p)
    if '#PATCHED-FEAT' in s and p not in edits:
        errors.append(f'{p}: already patched (restore {p}.orig first)')
        return
    n = len(re.findall(old, s, flags=re.S)) if regex else s.count(old)
    if n < 1 or (count == 1 and n > 1 and not tag.endswith('first')):
        errors.append(f'{p}: "{tag or old[:60]}" found {n}x, expected 1')
        return
    s = re.sub(old, new, s, count=1, flags=re.S) if regex else s.replace(old, new, 1)
    edits[p] = s


# ---------------- models/piano2posi.py
P = 'models/piano2posi.py'
s = load(P)
if 'from mamba_ssm import Mamba' in s and 'try:\n    from mamba_ssm' not in s:
    sub(P, 'from mamba_ssm import Mamba',
        'try:\n    from mamba_ssm import Mamba\nexcept ImportError:  # only needed for --encoder_type mamba\n    Mamba = None',
        tag='mamba import')
sub(P, r'self\.audio_encoder_cont\.feature_extractor\._freeze_parameters\(\)[^\n]*',
    lambda m: m.group(0) + "\n"
    "        if getattr(args, 'freeze_audio', False) or getattr(args, 'feat_root', None):  #PATCHED-FEAT\n"
    "            self.audio_encoder_cont.requires_grad_(False)  # HuBERT fully frozen",
    regex=True, tag='freeze')
sub(P, '        if args.latest_layer == "sigmoid":',
    "        elif self.encoder_type == 'gru':  #PATCHED-FEAT\n"
    "            print('!!! Use GRU in position predictor !!!')\n"
    "            self.gru = nn.GRU(self.feature_dim, self.feature_dim // 2, num_layers=args.num_layer,\n"
    "                              batch_first=True, bidirectional=True)\n"
    "        elif self.encoder_type == 'mlp':\n"
    "            print('!!! Use per-frame MLP (no temporal context) in position predictor !!!')\n"
    "            self.mlp = nn.Sequential(nn.Linear(self.feature_dim, self.feature_dim), nn.ReLU(),\n"
    "                                     nn.Linear(self.feature_dim, self.feature_dim))\n\n"
    '        if args.latest_layer == "sigmoid":',
    tag='latest_layer')
sub(P, r'( +)countent = self\.processor\(.*?\.last_hidden_state\n',
    lambda m: (f"{m.group(1)}if audio.dim() == 3:  # pre-computed HuBERT features (B, N, C)  #PATCHED-FEAT\n"
               f"{m.group(1)}    hidden_states_cont = audio\n"
               f"{m.group(1)}else:\n"
               + ''.join(f'    {l}\n' if l.strip() else '\n' for l in m.group(0).rstrip('\n').split('\n'))),
    regex=True, tag='processor/hubert forward')
sub(P, r'( +)bs_out = self\.mamba_encoder\(hidden_states\)\n',
    lambda m: (m.group(0)
               + f"{m.group(1)[:-4]}elif self.encoder_type == 'gru':  #PATCHED-FEAT\n"
               f"{m.group(1)}bs_out = self.gru(hidden_states)[0]\n"
               f"{m.group(1)[:-4]}elif self.encoder_type == 'mlp':\n"
               f"{m.group(1)}bs_out = self.mlp(hidden_states)\n"),
    regex=True, tag='mamba forward')

# ---------------- datasets/PianoPose.py
D = 'datasets/PianoPose.py'
sub(D, '        self.adjust = args.adjust\n',
    "        self.adjust = args.adjust\n        self.feat_root = getattr(args, 'feat_root', None)  #PATCHED-FEAT\n",
    tag='adjust')
sub(D, "            audio_array, sampling_rate = librosa.load(os.path.join(audio_path), sr=16000)\n"
       "            with open(mano_json, 'r') as f:",
    "            feats = None\n"
    "            if self.feat_root:  # pre-computed HuBERT features instead of audio\n"
    "                feats = np.load(os.path.join(self.feat_root, up, video_name, seq_name + '.npy'))\n"
    "            else:\n"
    "                audio_array, sampling_rate = librosa.load(os.path.join(audio_path), sr=16000)\n"
    "            with open(mano_json, 'r') as f:",
    tag='librosa load (non-preload)')
sub(D, "            fps = mano_para['fps']\n",
    "            fps = mano_para['fps']\n"
    "            if feats is not None:  # dummy waveform of the right length keeps the window maths unchanged\n"
    "                audio_array = np.zeros(int(round(len(feats) / fps * 16000)), dtype=np.float32)\n",
    tag='fps')
sub(D, "            audio = audio_array[audio_begin:audio_end]\n",
    "            audio = audio_array[audio_begin:audio_end]\n"
    "            if feats is not None:\n"
    "                audio = feats[frame_begin:frame_end].astype(np.float32)\n",
    tag='audio slice first')
sub(D, "        outs = {'audio': audio",
    "        if getattr(self, 'feat_root', None) and not self.preload:  # features follow the pose frame count\n"
    "            audio = torch.as_tensor(audio)\n"
    "            if audio.shape[0] != data_left.shape[0]:\n"
    "                audio = F.interpolate(audio.T.unsqueeze(0), data_left.shape[0], mode='linear')[0].T\n"
    "        outs = {'audio': audio",
    tag='outs')

# ---------------- train.py / train_diffusion.py
for T in ('train.py', 'train_diffusion.py'):
    sub(T, "    parser.add_argument('--up_list', nargs='+', default=[])\n",
        "    parser.add_argument('--up_list', nargs='+', default=[])\n"
        "    parser.add_argument('--feat_root', type=str, default=None)  #PATCHED-FEAT\n"
        "    parser.add_argument('--freeze_audio', action='store_true')\n",
        tag=f'{T} up_list')
sub('train.py', "choices=['transformer', 'mamba']", "choices=['transformer', 'mamba', 'gru', 'mlp']",
    tag='train.py encoder choices')

# ---------------- datasets/show.py: render_result writes a video from the waveform; skip it for features
S = 'datasets/show.py'
sub(S, r'(?m)^([ \t]*)def render_result\(([^)]*)\):[^\n]*\n',
    lambda m: (m.group(0) + f"{m.group(1)}    if getattr({m.group(2).split(',')[1].strip().split('=')[0].strip()}, 'ndim', 1) > 1:"
               f"  # features, not a waveform  #PATCHED-FEAT\n{m.group(1)}        return\n"),
    regex=True, tag='show.py render_result')

if errors:
    print('NOTHING CHANGED. Problems:')
    for e in errors:
        print('  -', e)
    sys.exit(1)
for p, s in edits.items():
    shutil.copy(p, p + '.orig')
    open(p, 'w').write(s)
    print('patched', p, '(backup', p + '.orig)')
