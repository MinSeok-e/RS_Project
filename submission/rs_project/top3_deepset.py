import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .neural_ranker import QueryRanker,pack
from .query_tabular import fit_preprocessing
from .objective_bag_refit import loss_value,predict


def feature_transform(values,groups):
    result=np.empty((len(groups),12),np.float32)
    for u in np.unique(groups):
        ix=np.flatnonzero(groups==u);v=values[ix];z=(v-v.mean(0))/v.std(0).clip(1e-8)
        for j in range(3):
            order=np.argsort(-v[:,j],kind='stable');rank=np.empty(len(ix),int);rank[order]=np.arange(len(ix))
            result[ix,j*3]=z[:,j];result[ix,j*3+1]=rank/max(len(ix)-1,1);result[ix,j*3+2]=1/(61+rank)
        result[ix,9]=z.mean(1);result[ix,10]=z.std(1);result[ix,11]=z.max(1)-z.min(1)
    assert np.isfinite(result).all();return result

def fit(x,y,mask,ideal,mu,sd,c,seed,smoke):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Model(c,mu,sd).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);ids=np.arange(8 if smoke else len(x))
    for epoch in range(1 if smoke else c['epochs']):
        m.train();order=rng.permutation(ids)
        for start in range(0,len(order),16):
            ix=torch.tensor(order[start:start+16],device='cuda');loss=loss_value(m(x[ix],mask[ix]),y[ix],mask[ix],ideal[ix],c['objective']);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
    return m
