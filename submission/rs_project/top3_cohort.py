import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def draw(z,pool,n,seed):
    rng=np.random.default_rng(seed);g=z['groups'][pool];y=z['y'][pool];counts=np.bincount(g,minlength=3050);pos=np.bincount(g,weights=y,minlength=3050);valid=np.flatnonzero((pos>0)&(counts-pos>=7));assert len(valid)>=n//8
    out=[]
    for q in rng.choice(valid,n//8,False):
        ix=pool[g==q];yy=z['y'][ix];out.append(int(rng.choice(ix[yy>0])));out.extend(rng.choice(ix[yy==0],7,False).tolist())
    return rng.permutation(np.asarray(out,np.int64))
