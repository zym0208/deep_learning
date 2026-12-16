import sys,numpy as np
sys.path.insert(0,'output/PlayingByEar/Live')
from lbs import Mano
m=Mano('D:/PianoDemo/live/MANO_RIGHT.pkl')
i=[744,320,443,554,671]
p=m.par.copy();p[0]=-1
np.savez_compressed('tmp/tips.npz',J=m.J,pa=p,mean=m.mean,v=m.v[i],w=m.W[i],D=m.posedirs[i].astype('f'))

