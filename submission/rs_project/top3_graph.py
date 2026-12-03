import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .neural_ranker import QueryRanker
from .objective_bag_refit import loss_value


def message(h,idx,w):
    batch=torch.arange(len(h),device=h.device)[:,None,None];v=h[batch,idx];return (v*w[...,None]).sum(2)/w.sum(2,keepdim=True).clamp_min(1e-8)

class Model(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.k=c['neighbors'];self.phi=nn.Sequential(nn.Linear(120,64),nn.GELU(),nn.Dropout(.1));self.layers=nn.ModuleList([nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.1)) for _ in range(c['layers'])]);self.head=nn.Linear(64,1);self.base=QueryRanker(120,128,'deepset') if c.get('base',True) else None
        if self.base is not None:nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        if c.get('attention'):self.q=nn.Linear(64,32,bias=False);self.key=nn.Linear(64,32,bias=False)
    def forward(self,x,mask,idx,w):
        idx,w=idx[...,:self.k],w[...,:self.k];h=self.phi(x)
        for layer in self.layers:
            if self.c.get('attention'):
                keys=self.key(h)[torch.arange(len(h),device=h.device)[:,None,None],idx];a=(self.q(h)[:,:,None]*keys).sum(-1)/(32**.5);a=(a+torch.log(w.clamp_min(1e-8))).masked_fill(w<=0,-1e4);weight=torch.softmax(a,-1)*(w>0)
            else:weight=w
            h=h+layer(torch.cat([h,message(h,idx,weight)],-1))
        s=self.head(h).squeeze(-1)
        if self.base is not None:s=s+self.base(x,mask)
        return s.masked_fill(~mask,-1e4)

def predict(m,x,mask,idx,w):
    m.eval()
    with torch.no_grad():return torch.cat([m(x[lo:lo+16],mask[lo:lo+16],idx[lo:lo+16],w[lo:lo+16]) for lo in range(0,len(x),16)]).cpu().numpy()

def fit(x,y,mask,ideal,idx,w,c,seed,smoke):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Model(c).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);ids=np.arange(8 if smoke else len(x))
    for ep in range(1 if smoke else c['epochs']):
        m.train();order=rng.permutation(ids)
        for lo in range(0,len(order),16):
            ii=torch.tensor(order[lo:lo+16],device='cuda');s=m(x[ii],mask[ii],idx[ii],w[ii]);loss=loss_value(s,y[ii],mask[ii],ideal[ii],c['objective']);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
    return m
