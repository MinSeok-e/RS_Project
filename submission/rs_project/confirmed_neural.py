import gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import ndtri
from .confirmed_official_mlp import MLP

class Model(nn.Module):
    def __init__(self,c,d):
        super().__init__();assert c["kind"]=="mlp";self.kind="mlp";self.net=MLP(d_in=d,d_out=1,n_blocks=3,d_block=128,dropout=.1)
    def forward(self,x):return self.net(x).squeeze(-1)


def prepare(raw):
    keep=np.flatnonzero(np.ptp(raw,axis=0)>1e-10);grid=np.linspace(0,1,min(1024,len(raw)));knots=np.quantile(raw[:,keep],grid,axis=0)
    return dict(keep=keep,grid=grid,knots=knots)

def transform(pp,raw):
    result=np.empty((len(raw),len(pp['keep'])),np.float32)
    for j,col in enumerate(pp['keep']):
        # Symmetric interpolation averages the two ranks of tied training values.
        value=raw[:,col].astype(np.float64);q=pp['knots'][:,j];g=pp['grid'];u=.5*(np.interp(value,q,g)-np.interp(-value,-q[::-1],-g[::-1]));result[:,j]=ndtri(np.clip(u,1e-5,1-1e-5))
    assert np.isfinite(result).all();return np.ascontiguousarray(result)

@torch.no_grad()
def predict(m,x,batch=256):
    m.eval();v=torch.cat([m(x[i:i+batch]) for i in range(0,len(x),batch)]).cpu().numpy();assert np.isfinite(v).all();return v

def metric(v,g,items,y,ideal):
    result=[]
    for group in np.unique(g):
        ix=np.flatnonzero(g==group);order=np.lexsort((items[ix],-v[ix]))[:20];result.append(float(np.sum(y[ix[order]]/np.log2(np.arange(2,len(order)+2)))/ideal[group]))
    return float(np.mean(result))

def train(raw,y,w,c,seed,epochs,val=None,pilot=False):
    start=time.monotonic();torch.manual_seed(seed);rng=np.random.default_rng(seed);pp=prepare(raw);x=torch.from_numpy(transform(pp,raw)).cuda();yy=torch.from_numpy(y.astype(np.float32)).cuda();ww=torch.from_numpy((w/w.mean()).astype(np.float32)).cuda();m=Model(c,x.shape[1]).cuda();params=m.net.make_parameter_groups() if c['kind']=='ft' else m.parameters();opt=torch.optim.AdamW(params,lr=c['lr'],weight_decay=c['weight_decay']);history=[];best=-float('inf');selected=epochs;stale=0
    if val is not None:vx=torch.from_numpy(transform(pp,val['raw'])).cuda()
    for epoch in range(1,epochs+1):
        t=time.monotonic();m.train();order=rng.permutation(len(x));total=0
        for j in range(0,len(order),256):
            ii=torch.as_tensor(order[j:j+256],device='cuda');loss=(torch.nn.functional.binary_cross_entropy_with_logits(m(x[ii]),yy[ii],reduction='none')*ww[ii]).mean();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(ii)
        row=dict(epoch=epoch,loss=total/len(x),train_seconds=time.monotonic()-t)
        if val is not None and (epoch in [1,2,4,8,16,32,64] or epoch==epochs):
            t=time.monotonic();v=predict(m,vx);value=metric(v,val['groups'],val['items'],val['y'],val['ideal']);row.update(inner_ndcg20=value,eval_seconds=time.monotonic()-t)
            if value>best+1e-12:best=value;selected=epoch;stale=0
            else:stale+=1
        history.append(row);print('EPOCH',c['name'],seed,'select' if val is not None else 'refit',json.dumps(row),flush=True)
        if val is not None and stale>=3:break
    return m,pp,dict(selected_epoch=selected,history=history,seconds=time.monotonic()-start,rows=len(x))
