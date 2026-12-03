import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(ids,ctx,users,items):
    log=np.log1p(ids.astype(np.float64));active=np.sort(log[ctx.active]);a=log[items];percent=(np.searchsorted(active,a)+.5)/len(active);columns=[(a-active.mean())/max(active.std(),.25),percent,*[np.maximum(percent-k,0) for k in [.25,.5,.75]]];other=np.zeros((len(users),7))
    for u,h in enumerate(ctx.histories):
        ix=np.flatnonzero(users==u)
        if not len(ix):continue
        history=log[h];hs=np.sort(history);scale=max(history.std(),.25);v=a[ix];delta=np.clip((v-history.mean())/scale,-5,5);pos=np.searchsorted(hs,v);near=np.minimum(abs(v-hs[np.maximum(pos-1,0)]),abs(v-hs[np.minimum(pos,len(hs)-1)]))/scale
        other[ix]=np.stack([delta,abs(delta),np.exp(-.5*delta**2),np.searchsorted(hs,v,side='right')/len(hs),np.clip((v-history[-10:].mean())/scale,-5,5),np.minimum(near,5),(v>history.max()).astype(float)],1)
    return np.column_stack([*columns,other]).astype(np.float32)
