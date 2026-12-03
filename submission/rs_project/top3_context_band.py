import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def choose(z,c,seed):
    rng=np.random.default_rng(seed);counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)];rows=[];teacher=z['x'][:,[108,111,114]].mean(1);np.testing.assert_allclose(teacher,z['x'][:,117],rtol=1e-5,atol=1e-5)
    for q in range(len(counts)):
        ix=np.arange(starts[q],starts[q+1]);band=ix[np.argsort(-teacher[ix],kind='stable')[:c['band']]];pos=band[z['y'][band]>0];neg=band[z['y'][band]==0];n=min(c['positive_cap'],len(pos),len(neg)//7)
        if n:rows.extend(rng.choice(pos,n,False).tolist());rows.extend(rng.choice(neg,7*n,False).tolist())
    result=rng.permutation(np.asarray(rows,np.int64));assert len(np.unique(result))==len(result);return result
