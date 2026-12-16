import numpy as np,glob,os,csv
rows=[]
for f in glob.glob('D:/PianoDemo/fetched/clips/*_gt.npz'):
 g=np.load(f)
 for typ in ['gt','s2c_orig','ftreal','hcaa']:
  p=np.load(f.replace('_gt.npz','_'+typ+'.npz'))
  for side in ['right','left']:
   y=g[side+'_trans'];x=p[side+'_trans'];m=g['valid_'+side].reshape(-1)>.5
   if m.any():rows.append([os.path.basename(f)[:-7],typ,side,m.sum(),np.linalg.norm((y-x)[m,:2],axis=1).mean()*100,*list(x[m,:2].std(0)*1000)])
with open(os.path.join(os.path.dirname(__file__),'Clip_audit.csv'),'w',newline='') as f:
 w=csv.writer(f);w.writerow(['clip','model','hand','valid frames','mean xy error cm','x std mm','y std mm']);w.writerows(rows)
for typ in ['gt','s2c_orig','ftreal','hcaa']:
 a=np.array([r[4:] for r in rows if r[1]==typ and r[2]=='right']);print(typ,len(a),a.mean(0),a.min(0),a.max(0))
