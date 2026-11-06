"""Query rankers inspired by TabM/BatchEnsemble and numerical embeddings.

Method sources: https://github.com/yandex-research/tabm (ICLR2025),
https://github.com/yandex-research/rtdl-num-embeddings (NeurIPS2022).
This is a local ranking adaptation, not a reproduction of either paper:
masked query context and multi-positive ranking losses are task-specific.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def fit_preprocessing(features,bins=4,seed=2020):
    mean=features.mean(0);std=features.std(0).clip(1e-5)
    rng=np.random.default_rng(seed)
    subset=features if len(features)<=100000 else features[rng.choice(len(features),100000,replace=False)]
    knots=np.quantile((subset-mean)/std,np.linspace(0,1,bins+1),axis=0).T.astype(np.float32)
    return mean,std,knots


class EfficientLinear(nn.Module):
    def __init__(self,din,dout,members,first=False):
        super().__init__();self.weight=nn.Parameter(torch.empty(dout,din));nn.init.kaiming_uniform_(self.weight,a=math.sqrt(5))
        self.r=nn.Parameter(torch.ones(members,din));self.s=nn.Parameter(torch.ones(members,dout));self.bias=nn.Parameter(torch.zeros(members,dout))
        if first:
            with torch.no_grad():self.r.bernoulli_(.5).mul_(2).sub_(1)
    def forward(self,x):return F.linear(x*self.r,self.weight)*self.s+self.bias


class TabularQueryRanker(nn.Module):
    def __init__(self,n_features,knots,hidden=128,members=4,embedding='raw',context=True,dropout=.1):
        super().__init__();self.members=members;self.embedding=embedding;self.context=context
        self.register_buffer('knots',torch.as_tensor(knots,dtype=torch.float32))
        bins=self.knots.shape[1]-1
        dim=n_features*(bins+1) if embedding=='ple' else n_features
        self.first=EfficientLinear(dim,hidden,members,first=True)
        self.second=EfficientLinear(hidden*(3 if context else 1),hidden,members)
        self.third=EfficientLinear(hidden,hidden,members)
        self.head=nn.Parameter(torch.empty(members,hidden));nn.init.normal_(self.head,std=hidden**-.5)
        self.bias=nn.Parameter(torch.zeros(members));self.dropout=nn.Dropout(dropout)
    def embed(self,x):
        x=x.clamp(-20,20)
        if self.embedding=='raw':return x
        phi=((x[...,None]-self.knots[:,:-1])/(self.knots[:,1:]-self.knots[:,:-1]).clamp_min(1e-5)).clamp(0,1)
        return torch.cat((x,phi.flatten(-2)),dim=-1)
    def components(self,x,mask):
        h=self.dropout(F.relu(self.first(self.embed(x)[:,:,None,:])))
        if self.context:
            mean=(h*mask[:,:,None,None]).sum(1)/mask.sum(1)[:,None,None]
            maximum=h.masked_fill(~mask[:,:,None,None],-torch.inf).max(1).values
            h=torch.cat((h,mean[:,None].expand_as(h),maximum[:,None].expand_as(h)),dim=-1)
        h=self.dropout(F.relu(self.second(h)));h=self.dropout(F.relu(self.third(h)))
        return ((h*self.head).sum(-1)+self.bias).masked_fill(~mask[:,:,None],-1e4)
    def forward(self,x,mask):return self.components(x,mask).mean(-1)


def member_loss(scores,y,mask,idcg,objective):
    from .neural_ranker import ranking_loss
    return torch.stack([ranking_loss(scores[:,:,j],y,mask,idcg,objective)
                        for j in range(scores.shape[-1])]).mean()
