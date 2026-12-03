import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def transform(prob,groups):
    p=prob.astype(np.float64).clip(1e-8,1-1e-8);v=np.log(p)-np.log1p(-p)
    out=np.empty((len(p),6),np.float32)
    for q in np.unique(groups):
        ii=np.flatnonzero(groups==q);values=v[ii];rank=np.empty(len(ii),int)
        rank[np.argsort(-values,kind='stable')]=np.arange(len(ii))
        out[ii,0]=values;out[ii,1]=(values-values.mean())/max(values.std(),1e-8)
        out[ii,2]=rank/max(len(ii)-1,1);out[ii,3]=1/(61+rank)
        out[ii,4]=p[ii];out[ii,5]=-p[ii]*np.log(p[ii])-(1-p[ii])*np.log1p(-p[ii])
    assert np.isfinite(out).all()
    return out
