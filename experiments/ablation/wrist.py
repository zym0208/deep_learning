import sys,json,os,torch,argparse,numpy as np
from pathlib import Path
w=Path.cwd()
m=Path(os.environ['VSC_SCRATCH'])/'PianoMotion10M'
sys.path.insert(0,str(m))
os.chdir(m)
from models.piano2posi import Piano2Posi
S=Path('/scratch/leuven/395/vsc39592/shared_yumin')
H=S/'cache_m2_hcaa'
config=Path(os.environ['VSC_SCRATCH'])/'m2_logs/m2_hcaa'
a=argparse.Namespace(**json.loads((config/'args_posi.txt').read_text()))
a.hidden_type='audio_f'
model=Piano2Posi(a)
sd=torch.load(next((S/'m2f_posi_tf4').glob('*9000-*.ckpt')),map_location='cpu',weights_only=False)['state_dict']
model.load_state_dict(sd,strict=True)
model.eval()
items=json.load(open(H/'splits.json'))['test']
def clear_mask(module,args,kwargs):
 kwargs['tgt_mask']=None
 return args,kwargs
out=[]
with torch.inference_mode():
 for i in items:
  c=i['clip']
  x=torch.from_numpy(np.load(S.parent/'pm_feats_hubert_base'/i['up']/i['video']/(c+'.npy'))[:240]).float()[None]
  g=np.load(S/'cache_8020'/(c+'_gt.npz'))
  mask=g['valid_right'].ravel()>.5
  if not mask.any():continue
  gt=g['right_trans'][mask,:2]
  cached=np.load(H/(c+'_s2c.npz'))['right_trans'][mask,:2]
  def pred(z):return model(z,240)[0].numpy()[mask,:2]*1.5
  old=pred(x)
  hook=model.transformer_decoder.register_forward_pre_hook(clear_mask,with_kwargs=True)
  full=pred(x)
  hook.remove()
  bat=pred(x.repeat(2,1,1))
  met=lambda t:[np.linalg.norm(t-gt,axis=1).mean()*100,t[:,1].std()*1000,t[:,0].std()*1000]
  out.append([c,int(mask.sum()),met(gt),met(cached),met(old),met(full),met(bat),np.abs(full-bat).max()*1000,np.abs(old-cached).max()*1000])
  if len(out)==1:print(out[0],flush=True)
json.dump(out,open(w/'wrist.json','w'),default=float)
print(len(out),'xy cm, y sd mm, x sd mm')
for j in range(2,7):
 t=np.array([i[j] for i in out])
 print(j,np.average(t[:,0],weights=[i[1] for i in out]),t[:,1:].mean(0))
print('max deltas mm',np.max([i[-2:] for i in out],axis=0))
