import sys,json,argparse
from pathlib import Path
import numpy as np
B=Path('D:/PianoDemo/fetched')
W=B/'weights/m2_hcaa'
NAME='Model 2 + HCAA'
sys.path[:0]=[str(B/'code/PianoMotion10M'),str(B/'code')]
def load():
 import torch
 from models.piano2posi import Piano2Posi
 from models.denoise_diffusion import GaussianDiffusion1D_piano2pose
 from hcaa_unet import Unet1D_HCAA
 torch.serialization.add_safe_globals([argparse.Namespace])
 torch.manual_seed(0)
 a=argparse.Namespace(**json.loads((W/'args.txt').read_text()))
 ap=argparse.Namespace(**json.loads((W/'args_posi.txt').read_text()))
 ap.hidden_type=a.hidden_type
 ap.wav2vec_path=str(B/'weights/hubert-base-ls960')
 pos=Piano2Posi(ap)
 net=Unet1D_HCAA(dim=a.unet_dim,dim_mults=(1,2,4,8),channels=a.bs_dim,remap_noise=a.remap_noise,condition=True,guide=a.xyz_guide,guide_dim=6,condition_dim=768,encoder_type=a.encoder_type,num_layer=a.num_layer)
 m=GaussianDiffusion1D_piano2pose(net,pos,seq_length=240,timesteps=a.timesteps,objective='pred_v')
 sd=torch.load(W/'piano2pose-iter=14000-val_loss=0.0518245628246894.ckpt',map_location='cpu',weights_only=True,mmap=True)['state_dict']
 print('checkpoint',len(sd),sum(k.startswith('piano2posi.') for k in sd))
 m.load_state_dict(sd,strict=True)
 return m.cuda().eval()
def predict(m,audio):
 import torch
 with torch.no_grad():
  x=m.piano2posi.processor(audio,sampling_rate=16000,return_tensors='pt').input_values.cuda()
  h=m.piano2posi.audio_encoder_cont(x,frame_num=240).last_hidden_state
  p,g=m.sample(h,240,1)
  p=p[0].T.cpu().numpy()*np.pi
  g=g[0].T.cpu().numpy()*np.array([1.5,1.5,25]*2,dtype=np.float32)
  assert np.isfinite(p).all() and np.isfinite(g).all()
  print('wrist std',g.std(0))
  return dict(right_pose=p[:,:48],left_pose=p[:,48:],right_trans=g[:,:3],left_trans=g[:,3:])


