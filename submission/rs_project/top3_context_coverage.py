import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def choose(z,c,seed):
    rng=np.random.default_rng(c['seed']);counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)];rows=[]
    for q in range(len(counts)):
        ix=np.arange(starts[q],starts[q+1]);pos=ix[z['y'][ix]>0];neg=ix[z['y'][ix]==0];cap=c['positive_cap'] or len(pos);n=min(cap,len(pos),len(neg)//c['negative_ratio'])
        if n:rows.extend(rng.choice(pos,n,False).tolist());rows.extend(rng.choice(neg,c['negative_ratio']*n,False).tolist())
    return rng.permutation(np.asarray(rows,dtype=np.int64))
