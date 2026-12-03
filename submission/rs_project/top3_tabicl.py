import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,'report/round480/deps')
from tabicl import TabICLClassifier


def choose(z,c,seed):
    rng=np.random.default_rng(seed)
    if c['sampling']=='all_queries':
        counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)];rows=[]
        for q in range(len(counts)):
            cand=np.arange(starts[q],starts[q+1]);pos=cand[z['y'][cand]>0];neg=cand[z['y'][cand]==0];n=min(c['positive_cap'],len(pos),len(neg)//7)
            if n:rows.extend(rng.choice(pos,n,replace=False).tolist());rows.extend(rng.choice(neg,7*n,replace=False).tolist())
        return rng.permutation(np.asarray(rows,dtype=np.int64))
    if c['sampling']=='uniform':return rng.choice(len(z['y']),c['rows'],replace=False)
    if c['sampling']=='stratified':
        pos=rng.choice(np.flatnonzero(z['y']>0),c['rows']//8,replace=False);neg=rng.choice(np.flatnonzero(z['y']==0),c['rows']-len(pos),replace=False);return rng.permutation(np.r_[pos,neg])
    counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)];valid=[u for u in range(len(counts)) if z['y'][starts[u]:starts[u+1]].sum()>0 and (z['y'][starts[u]:starts[u+1]]==0).sum()>=7];queries=rng.choice(valid,c['rows']//8,replace=False);rows=[]
    for q in queries:
        candidates=np.arange(starts[q],starts[q+1]);rows.append(int(rng.choice(candidates[z['y'][candidates]==1])));rows.extend(rng.choice(candidates[z['y'][candidates]==0],7,replace=False).tolist())
    return rng.permutation(np.array(rows,dtype=np.int64))
