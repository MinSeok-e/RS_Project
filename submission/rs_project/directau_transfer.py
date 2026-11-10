"""Selected DirectAU MF specialist and two rare-item transfer rules.
Objective: Wang et al., KDD2022, https://github.com/THUwangcy/DirectAU .
The two inference rules are project experiments, not claims from that paper.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .ensemble import transform

class DirectAU(nn.Module):
    def __init__(self,n_users,n_items,dim=64):
        super().__init__()
        self.user=nn.Parameter(torch.empty(n_users,dim));self.item=nn.Parameter(torch.empty(n_items,dim))
        # Preserve CPU RNG consumption of the original executed shared encoder.
        nn.init.xavier_uniform_(self.user);nn.init.xavier_uniform_(self.item)
    def forward(self):
        z=torch.stack([torch.cat([self.user,self.item])]).mean(0)
        return z[:len(self.user)],z[len(self.user):]

def uniformity(z):
    z=F.normalize(z,dim=1);d=(2-2*z@z.T).clamp_min(0)
    mask=~torch.eye(len(z),dtype=torch.bool,device=z.device)
    return torch.logsumexp((-2*d)[mask],0)-torch.log(mask.sum().to(z.dtype))

def fit(x,seed,epochs=20):
    torch.manual_seed(seed);m=DirectAU(*x.shape).cuda()
    nn.init.xavier_normal_(m.user);nn.init.xavier_normal_(m.item)
    pairs=torch.nonzero(x,as_tuple=False);opt=torch.optim.Adam(m.parameters(),lr=.001)
    for ep in range(epochs):
        order=torch.randperm(len(pairs),device=x.device)
        for start in range(0,len(order),1024):
            pair=pairs[order[start:start+1024]];u,i=m()
            ue,ie=F.normalize(u[pair[:,0]],dim=1),F.normalize(i[pair[:,1]],dim=1)
            loss=(ue-ie).square().sum(1).mean()+(uniformity(ue)+uniformity(ie))/2
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    m.eval();return m

def scores(m,active,shape):
    with torch.no_grad():u,i=m();a=(u@i.T).cpu().numpy()
    out=np.zeros(shape,np.float32);out[:,active]=a;return out

def ranks_of(score,eligible):
    a=score.copy();a[~eligible]=-np.inf;order=np.argsort(-a,axis=1,kind='stable');rank=np.empty(order.shape,np.int32)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(1,a.shape[1]+1),a.shape),1)
    return rank

def transfer(base,specialist,fit_matrix,method,amount):
    seen=fit_matrix.astype(bool);pop=seen.sum(0);eligible=~seen&(pop>0)[None];rare=(pop>=1)&(pop<=5)
    b=61*transform(base,eligible,'rrf');au=61*transform(specialist,eligible,'rrf');r=rare[None]&eligible
    if method=='history_gate':
        frac=(seen*rare[None]).sum(1)/seen.sum(1);overall=(seen*rare[None]).sum()/seen.sum()
        gate=np.clip(frac/max(overall,1e-8),0,2);b+=amount*r*au*gate[:,None]
    elif method=='one_slot':
        br,ar=ranks_of(base,eligible),ranks_of(specialist,eligible)
        candidate=r&(br>20)&(br<=amount)&(ar<=20)
        for u in range(len(b)):
            ix=np.flatnonzero(candidate[u])
            if len(ix):b[u,ix[np.argmin(ar[u,ix])]]=np.float32(.5*(61/79+61/80))
    else:raise ValueError('Only the two submitted methods are supported')
    return b
