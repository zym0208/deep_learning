from pathlib import Path
import numpy as np,sys,json
S=Path('/scratch/leuven/395/vsc39592/shared_yumin')
root=S.parent/'pianomotion_8020'
sys.path[:0]=[str(S/'dl_repo/parnia'),str(S/'dl_repo')]
from eval_metrics import eval_clip,rodrigues
sys.path.insert(0,str(S/"dl_repo/refiner"))
from keypress import read_midi_notes,fit_keyboard,keypress_scores,image_plane
exec(open("midiread.py").read())
m=np.load('tips.npz')
J,pa,mean,v,w,D=[m[k] for k in ['J','pa','mean','v','w','D']]
def tips(data):
 pts=[]
 for side in ['right','left']:
  p=data[side+'_pose'].reshape(-1,16,3).astype(float)
  p[:,1:]+=mean.reshape(15,3)
  R=rodrigues(p)
  G=np.zeros((len(p),16,4,4))
  for i in range(16):
   A=G[:,i];A[:,:3,:3]=R[:,i];A[:,3,3]=1
   A[:,:3,3]=J[i]-(J[pa[i]] if i else 0)
   if i:G[:,i]=G[:,pa[i]]@A
  G[:,:,:3,3]-=np.einsum('tijk,ik->tij',G[:,:,:3,:3],J)
  T=np.einsum('vi,tijk->tvjk',w,G)
  V=v+np.einsum('ijk,tk->tij',D,(R[:,1:]-np.eye(3)).reshape(len(p),-1))
  y=np.einsum('tvjk,tvk->tvj',T[:,:,:3,:3],V)+T[:,:,:3,3]+data[side+'_trans'][:,None,:]
  if side=='left':y[:,:,0]*=-1
  if 'valid_'+side in data:y[data['valid_'+side].ravel()<.5]=np.nan
  pts.append(y)
 return image_plane(np.concatenate(pts,1))
ds=[S/x for x in ('cache_8020','cache_ft_real','cache_m2','cache_m2_hcaa')]
ds.append(Path("predictions"))
items=json.load(open(ds[-1]/'splits.json'))['test']
test={l.split()[-1] for l in open(root/'test.txt') if l.strip()}
assert len(items)==197 and all(i['video'] in test for i in items)
out=[]
for i in items:
 c=i['clip']
 gf=[d/(c+'_gt.npz') for d in ds]
 pf=[d/(c+'_s2c.npz') for d in ds]
 g=dict(np.load(gf[0]))
 r=[eval_clip(str(f),str(gf[0]),(J,pa,mean),True) for f in pf]
 if r[0] is None:print('NO_VALID',c)
 xs=[g]+[dict(np.load(f)) for f in pf]
 ok=g['valid_right'].ravel()>.5
 sd=[float(x['right_trans'][ok,1].std()*1000) for x in xs] if ok.any() else []
 out.append(dict(clip=c,r=r,sd=sd))
print('Motion done',len(out),flush=True)
def summary():
 m=np.array([[[r[k] for k in ['rot_all_deg','rot_fingers_deg','wrist_xy_cm','mpjpe_rr_mm']] for r in i['r']] for i in out if i['sd']])
 print('MOTION',len(m),m.mean(0),'Y_SD',np.mean([i['sd'] for i in out if i['sd']],0),'WINS',np.sum(m[:,1,:]<m[:,0,:],0),np.sum(m[:,3,:]<m[:,2,:],0),flush=True)
summary()
json.dump(out,open('motion.json','w'),default=float)
for row,i in zip(out,items):
 c=i['clip']
 try:
  midi,t=clip_midi(root,i['up'],i['video'],c)
  notes=read_midi_notes(midi,t,8)
  gt=tips(dict(np.load(ds[0]/(c+'_gt.npz'))))
  kb=fit_keyboard(gt,notes,30)
  if kb is None or kb['rms_keys']>=1:continue
  ts=[gt]+[tips(dict(np.load(d/(c+'_s2c.npz')))) for d in ds]
  a=[keypress_scores(x,notes,30,kb,0.5) for x in ts]
  row['hit']=[float(x['hit'].mean()) for x in a]
 except Exception as e:
  print('KEYERR',c,repr(e)[:90])
  if row==out[0]:raise
h=[i['hit'] for i in out if 'hit' in i]
print('KEYS',len(h),np.mean(h,0))
json.dump(out,open('audit.json','w'),default=float)

