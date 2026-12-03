"""Selected MLP component from the TabR adapter (retrieval disabled).
Adapted from yandex-research/tabular-dl-tabr, revision
17baa9082506f8e7a0f8d11bb1e08212926a1507; see licenses/TabR_LICENSE.txt.
"""
import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .top3_tabicl import choose


class Model(nn.Module):
    def __init__(self,dim,c):
        super().__init__();self.c=c;h=128;self.linear=nn.Linear(dim,h);self.K=nn.Linear(h,h);self.label=nn.Embedding(2,h);nn.init.uniform_(self.label.weight,-1,1);self.T=nn.Sequential(nn.Linear(h,2*h),nn.ReLU(),nn.Dropout(.1),nn.Linear(2*h,h,bias=False));self.drop=nn.Dropout(.1);self.block=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.ReLU(),nn.Dropout(.1),nn.Linear(h*2,h));self.head=nn.Sequential(nn.LayerNorm(h),nn.ReLU(),nn.Linear(h,1))
    def forward(self,x,users,memory,labels,musers,encoded=None):
        h=self.linear(x)
        if self.c['neighbors']:
            k=self.K(h);ck=self.K(self.linear(memory)) if encoded is None else encoded
            with torch.no_grad():
                dist=k.square().sum(1,keepdim=True)+ck.square().sum(1)[None]-2*k@ck.T;dist=dist.masked_fill(users[:,None]==musers[None],torch.inf);idx=dist.topk(self.c['neighbors'],largest=False,sorted=True).indices
                assert not (musers[idx]==users[:,None]).any()
            keys=ck[idx];sim=-(k[:,None]-keys).square().sum(-1);prob=self.drop(torch.softmax(sim,-1));value=self.label(labels[idx])+self.T(k[:,None]-keys);h=h+(prob[...,None]*value).sum(1)
        return self.head(h+self.block(h)).squeeze(-1)

def train(z,x,y,users,memory,labels,musers,c,p,seed,smoke):
    torch.manual_seed(seed);m=Model(x.shape[1],c).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.0001);times=[]
    for ep in range(1 if smoke else p['epochs']):
        t=time.monotonic();ix=choose(z,{'sampling':'all_queries','positive_cap':2},seed*100+ep);ix=ix[:1024] if smoke else ix;m.train();losses=[]
        for lo in range(0,len(ix),p['batch']):
            ids=torch.as_tensor(ix[lo:lo+p['batch']],device='cuda');score=m(x[ids],users[ids],memory,labels,musers);loss=F.binary_cross_entropy_with_logits(score,y[ids]);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
        times.append(time.monotonic()-t);print('EPOCH',seed,ep,'rows',len(ix),'loss',np.mean(losses),'seconds',times[-1],flush=True)
    return m,times

@torch.no_grad()
def predict(m,ox,ou,memory,labels,musers):
    m.eval();encoded=m.K(m.linear(memory)) if m.c['neighbors'] else None;return np.concatenate([m(ox[i:i+256],ou[i:i+256],memory,labels,musers,encoded).cpu().numpy() for i in range(0,len(ox),256)])
