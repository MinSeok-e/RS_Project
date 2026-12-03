import numpy as np


def context(z,n,seed):
    rng=np.random.default_rng(seed);counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)];valid=[q for q in range(len(counts)) if np.any(z['y'][starts[q]:starts[q+1]]>0) and np.count_nonzero(z['y'][starts[q]:starts[q+1]]==0)>=7];qs=valid if n=='all' else rng.choice(valid,n//8,False);rows=[]
    for q in qs:
        ix=np.arange(starts[q],starts[q+1]);yy=z['y'][ix];rows.append(int(rng.choice(ix[yy>0])));rows.extend(rng.choice(ix[yy==0],7,False).tolist())
    ids=rng.permutation(np.asarray(rows,np.int64));assert len(ids)==len(np.unique(ids));return ids
