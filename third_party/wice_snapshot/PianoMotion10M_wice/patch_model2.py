"""Prepare the PianoMotion10M code (Model 2) for fine-tuning on the KU Leuven HPC.
Run once from the PianoMotion10M folder:  python3 patch_model2.py
"""
import re

def patch(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        if new in s:
            continue  # already patched
        assert s.count(old) == 1, f"{path}: could not find: {old[:60]!r}"
        s = s.replace(old, new)
    open(path, 'w').write(s)
    print('patched', path)

MAMBA_OLD = "from mamba_ssm import Mamba\n"
MAMBA_NEW = "try:\n    from mamba_ssm import Mamba  # optional, only for SSM models\nexcept Exception:\n    Mamba = None\n"

# 1. mamba_ssm is not installed on the HPC and the Transformer version does not need it
patch('models/piano2posi.py', [
    (MAMBA_OLD, MAMBA_NEW),
    ("HubertModel.from_pretrained(args.wav2vec_path)",
     "HubertModel.from_pretrained(args.wav2vec_path, attn_implementation='eager')"),
    ("Wav2Vec2Model.from_pretrained(args.wav2vec_path)",
     "Wav2Vec2Model.from_pretrained(args.wav2vec_path, attn_implementation='eager')"),
])
patch('models/denoise_diffusion.py', [(MAMBA_OLD, MAMBA_NEW)])

# 2. training script: fine-tuning + HPC fixes
patch('train_diffusion.py', [
    ("from torch.utils.tensorboard import SummaryWriter\n",
     "try:\n    from torch.utils.tensorboard import SummaryWriter\nexcept Exception:\n"
     "    class SummaryWriter:\n        def __init__(self, *a, **k): pass\n"
     "        def add_scalar(self, *a, **k): pass\n"),
    ("from datasets.show import render_result\n",
     "try:\n    from datasets.show import render_result  # needs OpenGL, fails on the HPC\n"
     "except Exception:\n    render_result = None\n"),
    ('    parser.add_argument("--continue_train", action=\'store_true\')\n',
     '    parser.add_argument("--continue_train", action=\'store_true\')\n'
     '    parser.add_argument("--pretrained_dir", type=str, default="", help="folder with the released checkpoint (fine-tuning)")\n'
     '    parser.add_argument("--wav2vec_path", type=str, default="checkpoints/hubert-base-ls960")\n'
     '    parser.add_argument("--num_workers", type=int, default=4)\n'),
    ("    args = get_args()\n    os.makedirs(",
     "    args = get_args()\n"
     "    if args.pretrained_dir:\n"
     "        # take the network settings from the released model so the weights fit\n"
     "        with open(os.path.join(args.pretrained_dir, 'args.txt')) as f:\n"
     "            pre = json.load(f)\n"
     "        for k in ['unet_dim', 'bs_dim', 'xyz_guide', 'remap_noise', 'hidden_type', 'encoder_type',\n"
     "                  'num_layer', 'timesteps', 'train_sec']:\n"
     "            if k in pre:\n"
     "                setattr(args, k, pre[k])\n"
     "        print('Model settings from pretrained args.txt:', {k: getattr(args, k) for k in ['unet_dim', 'bs_dim', 'encoder_type', 'num_layer', 'train_sec']})\n"
     "    os.makedirs("),
    ("batch_size=args.batch_size, shuffle=True, num_workers=16,",
     "batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,"),
    ("    with open(args.piano2posi_path + '/args.txt', 'r') as f:\n",
     "    posi_args_file = os.path.join(args.pretrained_dir, 'args_posi.txt') if args.pretrained_dir else args.piano2posi_path + '/args.txt'\n"
     "    with open(posi_args_file, 'r') as f:\n"),
    ("        dic['hidden_type'] = args.hidden_type\n",
     "        dic['hidden_type'] = args.hidden_type\n"
     "        if args.pretrained_dir:\n"
     "            dic['wav2vec_path'] = args.wav2vec_path\n"),
    ("    checkpoint_path = args.piano2posi_path + '/' + sorted([i for i in os.listdir(args.piano2posi_path) if '.ckpt' in i])[-1]\n"
     "    print('Piano2posi load from:', checkpoint_path)\n"
     "    checkpoint = torch.load(checkpoint_path)\n"
     "\n"
     "    piano2posi.load_state_dict(checkpoint['state_dict'])\n",
     "    if not args.pretrained_dir:  # with --pretrained_dir the position predictor weights come with the full checkpoint\n"
     "        checkpoint_path = args.piano2posi_path + '/' + sorted([i for i in os.listdir(args.piano2posi_path) if '.ckpt' in i])[-1]\n"
     "        print('Piano2posi load from:', checkpoint_path)\n"
     "        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)\n"
     "        piano2posi.load_state_dict(checkpoint['state_dict'])\n"),
    ("        state_dict = torch.load(out_dire + '/' + model_path)['state_dict']\n"
     "        diffusion.load_state_dict(state_dict)\n",
     "        state_dict = torch.load(out_dire + '/' + model_path, map_location='cpu', weights_only=False)['state_dict']\n"
     "        diffusion.load_state_dict(state_dict)\n"
     "    elif args.pretrained_dir:\n"
     "        ckpt = os.path.join(args.pretrained_dir, sorted(i for i in os.listdir(args.pretrained_dir) if i.endswith('.ckpt'))[-1])\n"
     "        print('Fine-tuning from:', ckpt)\n"
     "        diffusion.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict'])\n"),
    ("                    if v_idx == 0:\n",
     "                    if render_result is not None and v_idx == 0:\n"),
])
print('done')
