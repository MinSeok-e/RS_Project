import gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy import sparse
from .common import weighted_history
from .linear import transitions


def inputs(ctx):
    x=torch.tensor(ctx.x,dtype=torch.float64,device='cuda');pop=x.sum(0).clamp_min(1)
    recent=torch.tensor(weighted_history(ctx,half_life=20),dtype=torch.float64,device='cuda')
    rating=torch.tensor(weighted_history(ctx,rating_power=4)/625,dtype=torch.float64,device='cuda')
    return dict(binary=x,recent=recent,rating=rating,idf=x/pop.pow(.25)),pop

def ease_score(x,q,inv):
    ax=inv@x;diag=1-(x*ax).sum(0);assert torch.all(diag>1e-8)
    return ((q@x.T)@ax-q)/diag+q

def fit(ctx):
    values,pop=inputs(ctx);x=values['binary'];spec=[('binary',300.),('binary',30.),('rating',10.),('idf',30.)];inverses=[]
    for kind,lam in spec:
        z=values[kind];inverses.append(torch.linalg.inv(z@z.T+lam*torch.eye(610,device='cuda',dtype=torch.float64)).cpu())
    z=values['idf'];norm=z.square().sum(1).sqrt().clamp_min(1e-8);common=x@x.T;k=(z@z.T)/(norm[:,None]*norm[None]);k*=common/(common+20);k.fill_diagonal_(0);order=torch.argsort(k,descending=True,stable=True,dim=1)[:,:20];mask=torch.zeros_like(k,dtype=torch.bool).scatter_(1,order,True);k*=mask;k/=k.sum(1,keepdim=True).clamp_min(1e-8)
    ui=(x/x.sum(1,keepdim=True)).pow(.7);iu=(x/pop).pow(.7);rp=ui@iu.T
    counts=transitions(ctx.histories,x.shape[1],20);degree=np.asarray(counts.sum(1)).ravel();markov=(sparse.diags(1/degree.clip(1))@counts@sparse.diags(pop.cpu().numpy()**(-.5))).tocsr()
    return dict(spec=spec,inverses=inverses,knn=k.cpu(),rp=rp.cpu(),markov=markov,past_rows=ctx.data.train_rows,data_hashes=ctx.data.hashes)

def infer(state,ctx):
    np.testing.assert_array_equal(state['past_rows'],ctx.data.train_rows);assert state['data_hashes']==ctx.data.hashes;values,pop=inputs(ctx);x=values['binary'];out={}
    for (kind,lam),inv in zip(state['spec'],state['inverses']):
        out[f'ease_{kind}_{lam:g}']=ease_score(values[kind],values[kind],inv.cuda()).cpu().numpy().astype(np.float32)
    out['ease_recent']=ease_score(x,values['recent'],state['inverses'][0].cuda()).cpu().numpy().astype(np.float32)
    out['user_knn']=(state['knn'].cuda()@x).cpu().numpy().astype(np.float32)
    out['rp3']=((state['rp'].cuda()@(x/x.sum(1,keepdim=True)).pow(.7))/pop.pow(.6)).cpu().numpy().astype(np.float32)
    out['markov']=(sparse.csr_matrix(weighted_history(ctx,tail=10))@state['markov']).toarray().astype(np.float32)
    return out
