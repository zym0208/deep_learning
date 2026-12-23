import numpy as np, json,csv
a=json.load(open("audit.json"))
q=[i for i in a if i["sd"]]
w=np.array([i["r"][0]["frames"] for i in q])
x=np.array([[[r[k] for k in ["rot_all_deg","rot_fingers_deg","wrist_xy_cm","mpjpe_rr_mm"]] for r in i["r"]] for i in q])
h=np.array([i["hit"] for i in a if "hit" in i])
assert (len(a),len(q),int(w.sum()),len(h))==(197,196,45549,147)
g=np.random.default_rng(42)
# Order is pretrained, fine-tuned, baseline, HCAA, self-attention.
avg=np.column_stack([np.average(x,axis=0,weights=w),h.mean(0)[1:]*100])
assert np.isfinite(avg).all() and abs(avg[3,0]-15.7874)<.005
z=g.integers(len(q),size=(5000,len(q)))
t=(x[:,3]-x[:,4])[z]
b=np.sum(t*w[z,None],1)/w[z].sum(1)[:,None]
z=g.integers(len(h),size=(5000,len(h)))
b=np.column_stack([b,(h[:,4]-h[:,5])[z].mean(1)*100])
lo,hi=np.percentile(b,[2.5,97.5],axis=0)
with open("comparison.csv","w") as f:
 writer=csv.writer(f)
 writer.writerow(["model","rotation_deg","fingers_deg","wrist_cm","relative_mm","key_pct"])
 for name,v in zip(["S2C","FT","Model2","HCAA","Self","HCAA minus Self","CI low","CI high"],[*avg,avg[3]-avg[4],lo,hi]):
  writer.writerow([name,*np.round(v,6)])
print(open("comparison.csv").read())
