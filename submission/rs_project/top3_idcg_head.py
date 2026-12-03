import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import top3_deepset as core


class Model(nn.Module):
    def __init__(self,c,mu,sd):
        super().__init__();self.kind=c['architecture']
        if self.kind=='gated':
            cols=[108,111,114,121,127];self.register_buffer('mu',torch.tensor(mu[cols]));self.register_buffer('sd',torch.tensor(sd[cols]));self.phi=nn.Sequential(nn.Linear(132,64),nn.GELU(),nn.Dropout(.1));self.gate=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,5));nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        else:self.net=core.QueryRanker(132,c['width'],self.kind)
    def forward(self,x,mask):
        if self.kind=='gated':
            h=self.phi(x);mean=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True);mx=h.masked_fill(~mask[...,None],-torch.inf).max(1).values;g=torch.softmax(self.gate(torch.cat([h,mean[:,None].expand_as(h),mx[:,None].expand_as(h)],-1)),-1);s=(g*(x[...,[108,111,114,121,127]]*self.sd+self.mu)).sum(-1)
        else:s=self.net(x,mask)
        return s.masked_fill(~mask,-1e4)
