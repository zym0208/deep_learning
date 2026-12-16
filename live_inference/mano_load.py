import pickle, sys, numpy as np
class _Ch(object):
    def __init__(self, *a, **k): pass
    def __setstate__(self, st):
        self.__dict__.update(st if isinstance(st, dict) else {})
class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('chumpy'): return _Ch
        return super().find_class(mod, name)
def arr(x):
    if isinstance(x, _Ch):
        d = x.__dict__
        if 'x' in d: return np.asarray(d['x'])
        if 'a' in d and 'idxs' in d:   # chumpy Select: a.ravel()[idxs] reshaped
            return arr(d['a']).ravel()[d['idxs']].reshape(d['preferred_shape'])
        return np.asarray(arr(d.get('a')))
    if hasattr(x, 'toarray'): return x.toarray()
    return np.asarray(x)
def load(path):
    with open(path, 'rb') as f:
        d = _U(f, encoding='latin1').load()
    return {k: arr(v) if not isinstance(v, str) else v for k, v in d.items()}
if __name__ == '__main__':
    d = load(sys.argv[1])
    for k, v in d.items(): print(k, getattr(v, 'shape', v) if not isinstance(v,str) else v)
