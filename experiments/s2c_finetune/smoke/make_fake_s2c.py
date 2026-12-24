"""Tiny random S2C (same architecture code, tiny sizes) + fake 8020-style data, for CPU smoke tests.
Usage: python make_fake_s2c.py <out_dir> <S2C checkout>  (creates datasets/ and models/ __init__.py there)"""
import os, json, numpy as np, soundfile as sf, sys, argparse, torch
import sys as _s; OUT=_s.argv[1]; root=OUT+'/data'; S2C=_s.argv[2]
rng=np.random.default_rng(0)
splits={'train':6,'valid':3,'test':3}
for sp,n in splits.items():
    lines=[]
    for v in range(n):
        up=f'up{v%2}'; vid=f'BV{sp}{v:03d}'; lines.append(f'{up} {vid}\n')
        for s in range(2):
            seq=f'{vid}_seq_{s:04d}'
            os.makedirs(f'{root}/annotation/{up}/{vid}',exist_ok=True); os.makedirs(f'{root}/audio/{up}/{vid}',exist_ok=True)
            T=300
            def hand():
                a=np.zeros((T,62)); a[:,0]=(rng.random(T)>0.1); a[:,1:4]=rng.normal(0,0.05,(T,3)); a[:,4:52]=rng.normal(0,0.3,(T,48)); return a.tolist()
            json.dump({'left':hand(),'right':hand(),'fps':30,'adjust':[0,0.01,0.02],'start_frame':0},open(f'{root}/annotation/{up}/{vid}/{seq}.json','w'))
            sf.write(f'{root}/audio/{up}/{vid}/{seq}.mp3', rng.normal(0,0.02+0.3*rng.random(),16000*10).astype('float32'),16000,format='WAV')
    open(f'{root}/{sp}.txt','w').writelines(lines)
# tiny hubert
hp=OUT+'/hubert-base-tiny'; os.makedirs(hp,exist_ok=True)
from transformers import HubertConfig, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor
cfg=HubertConfig(hidden_size=768,num_hidden_layers=1,num_attention_heads=4,intermediate_size=128,conv_dim=(32,)*7,num_conv_pos_embeddings=16,num_conv_pos_embedding_groups=4,vocab_size=32)
sys.path.insert(0,S2C)
for sub in ('datasets','models'): open(f'{S2C}/{sub}/__init__.py','a').close()
from models.wav2vec import HubertModel
HubertModel(cfg).save_pretrained(hp)
json.dump({c:i for i,c in enumerate(['<pad>','<s>','</s>','<unk>','|']+list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))},open(hp+'/vocab.json','w'))
Wav2Vec2Processor(Wav2Vec2FeatureExtractor(), Wav2Vec2CTCTokenizer(hp+'/vocab.json')).save_pretrained(hp)
pd=OUT+'/pre/piano2pose'; os.makedirs(pd,exist_ok=True)
args=dict(unet_dim=16,bs_dim=96,xyz_guide=True,fusion=4,encoder_type='transformer',num_layer=1,train_sec=8,timesteps=int(os.environ.get('TS',30)),obj='pred_v',adjust=True,hidden_type='audio_f',remap_noise=True,return_beta=False,feature_dim=832,period=30,max_seq_len=5000)
ap=dict(feature_dim=32,bs_dim=6,loss_mode='naive_l1',encoder_type='transformer',num_layer=1,max_seq_len=900,period=30,latest_layer='tanh',wav2vec_path=hp,hidden_type='audio_f')
json.dump(args,open(pd+'/args.txt','w')); json.dump(ap,open(pd+'/args_posi.txt','w'))
from models.piano2posi import Piano2Posi
from models.denoise_diffusion import GaussianDiffusion1D_piano2pose, Unet1D
import copy
A=argparse.Namespace(**args); P=argparse.Namespace(**ap)
posi=Piano2Posi(P)
for side in ['left','right']:
    unet=Unet1D(dim=16,dim_mults=(1,2,4,8),channels=48,remap_noise=True,condition=True,guide=True,guide_dim=6,condition_dim=768,encoder_type='transformer',num_layer=1,feature_fusion=4)
    d=GaussianDiffusion1D_piano2pose(unet,copy.deepcopy(posi),seq_length=240,timesteps=A.timesteps,objective='pred_v')
    torch.save({'state_dict':d.state_dict()},f'{pd}/piano2pose-{side}.ckpt')
print('ok')
