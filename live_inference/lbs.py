import numpy as np
from mano_load import load
def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-8: return np.eye(3)
    k = r / th; K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*K@K
class Mano:
    def __init__(self, path):
        d = load(path)
        self.v = d['v_template']; self.f = d['f'].astype(np.int32); self.W = d['weights']
        self.Jr = d['J_regressor']; self.par = d['kintree_table'][0].astype(int)
        self.posedirs = d['posedirs']; self.mean = d['hands_mean']; self.shapedirs = d['shapedirs']
        self.J = self.Jr @ self.v
    def forward(self, pose, betas=None):  # pose (16,3) axis-angle, joint 0 = global
        v0 = self.v if betas is None else self.v + self.shapedirs[:, :, :len(betas)] @ np.asarray(betas)
        J = self.J if betas is None else self.Jr @ v0
        R = np.stack([rodrigues(p) for p in pose])
        pf = (R[1:] - np.eye(3)).reshape(-1)
        v = v0 + self.posedirs @ pf
        G = np.zeros((16,4,4))
        for i in range(16):
            T = np.eye(4); T[:3,:3] = R[i]
            T[:3,3] = J[i] - (J[self.par[i]] if i else 0)
            G[i] = T if i == 0 else G[self.par[i]] @ T
        Jt = G[:,:3,3].copy()
        for i in range(16): G[i,:3,3] -= G[i,:3,:3] @ J[i]
        A = np.einsum('vj,jab->vab', self.W, G)
        out = np.einsum('vab,vb->va', A[:,:3,:3], v) + A[:,:3,3]
        return out, Jt
if __name__ == '__main__':
    m = Mano('MANO_RIGHT.pkl')
    np.set_printoptions(precision=3, suppress=True)
    print('J', m.J); print('vmin', m.v.min(0), 'vmax', m.v.max(0)); print('par', m.par)
    # palm normal estimate: cross of (index_mcp - wrist) x (pinky_mcp - wrist)
    a = m.J[1]-m.J[0]; b = m.J[7]-m.J[0]; print('normal', np.cross(a,b)/np.linalg.norm(np.cross(a,b)))
    print('mean', m.mean.reshape(15,3))
