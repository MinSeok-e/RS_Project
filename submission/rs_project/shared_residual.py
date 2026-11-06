"""Fixed shared nonlinear residual ensemble for submitted context models."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .filter_sequence import sample_prefixes, configured_prefix_batch
from .adaptive_linear_context import context_matrix, rating_histories

class ResidualContext(nn.Module):
    def __init__(self,init,n_users,hidden=64,personal=False,dropout=.2):
        super().__init__();ni,d=init.shape;self.personal=personal
        self.encoder=nn.Parameter(init.clone());self.decoder=nn.Parameter(init.clone())
        self.layers=nn.Sequential(nn.LayerNorm(d*(3 if personal else 2)),nn.Linear(d*(3 if personal else 2),hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,d))
        if personal:self.user=nn.Embedding(n_users,d);nn.init.zeros_(self.user.weight)
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
        self.bias=nn.Parameter(torch.zeros(ni))
    def forward(self,recent,all_history,users):
        r=F.normalize(recent,p=2,dim=1)@self.encoder
        a=F.normalize(all_history,p=2,dim=1)@self.encoder
        pieces=[r,a]
        if self.personal:pieces.append(self.user(users))
        q=self.layers(torch.cat(pieces,dim=1))
        return q@self.decoder.T+self.bias


def svd_init(x,dim):
    z=x.astype(np.float64)/np.maximum(x.sum(0),1)[None]**.25
    _,u=np.linalg.eigh(z@z.T)
    e=z.T@u[:,-dim:];e=e/np.sqrt((e*e).mean())*.05
    return torch.as_tensor(e.astype(np.float32),device='cuda')


def inputs(histories,ratings,users,ends,n_items,c):
    recent=context_matrix(histories,users,ends,n_items,c,ratings)
    all_history=context_matrix(histories,users,ends,n_items,dict(c,half_life_fraction=0.,half_life=0),ratings)
    return recent,all_history


def predict(model,recent,all_history,base,active,shape):
    model.eval();values=[]
    with torch.no_grad():
        for start in range(0,len(recent),128):
            users=torch.arange(start,min(start+128,len(recent)),device='cuda')
            values.append((base[start:start+128]+model(recent[start:start+128],all_history[start:start+128],users)).cpu().numpy())
    score=np.full(shape,-1e6,np.float32);score[:,active]=np.concatenate(values);return score



def teacher_context(ctx,path):
    saved=torch.load(path,map_location='cpu',weights_only=False);active=saved['active'];np.testing.assert_array_equal(active,np.flatnonzero(ctx.active));c=saved['config']
    mapping=np.full(ctx.x.shape[1],-1,np.int64);mapping[active]=np.arange(len(active));histories=[mapping[h] for h in ctx.histories];ratings=rating_histories(ctx);lengths=np.array(list(map(len,histories)))
    weight=saved['weight'].cuda();recent,all_history=inputs(histories,ratings,np.arange(len(histories)),lengths,len(active),c)
    recent=torch.as_tensor(recent,device='cuda');all_history=torch.as_tensor(all_history,device='cuda');base=recent@weight
    return dict(active=active,c=c,histories=histories,ratings=ratings,lengths=lengths,weight=weight,recent=recent,all_history=all_history,base=base)



def fit(ctx,t,init,seed):
    assert not len(ctx.data.valid_rows)
    times=np.full((len(ctx.histories),len(t['active'])),-1,np.int32)
    for u,h in enumerate(t['histories']):times[u,h]=np.arange(len(h))
    times=torch.as_tensor(times,device='cuda');torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=ResidualContext(init,len(ctx.histories),64,False,.2).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    history=[]
    for epoch in range(1,16):
        model.train();users,ends=sample_prefixes(t['lengths'],t['c'],rng);_,targets=configured_prefix_batch(t['histories'],users,ends,t['c']);xx,aa=inputs(t['histories'],t['ratings'],users,ends,len(t['active']),t['c']);losses=[]
        for offset in range(0,len(users),256):
            sl=slice(offset,offset+256);u=torch.as_tensor(users[sl],device='cuda');end=torch.as_tensor(ends[sl],device='cuda');r=torch.as_tensor(xx[sl],device='cuda');h=torch.as_tensor(aa[sl],device='cuda');allowed=~((times[u]>=0)&(times[u]<end[:,None]));wanted=torch.as_tensor(targets[sl],device='cuda');valid=wanted>0;idx=(wanted-1).clamp_min(0);positive=torch.zeros_like(allowed);rr,cc=torch.where(valid);positive[rr,idx[rr,cc]]=True;assert allowed[positive].all()
            with torch.no_grad():teacher_logits=r@t['weight']
            delta=model(r,h,u);logits=teacher_logits+delta;negative=allowed&~positive;logneg=torch.logsumexp(logits.masked_fill(~negative,-1e4),dim=1);target=positive.float();mass=target.sum(1)
            loss=((F.softplus(logneg[:,None]-logits)*target).sum(1)/mass.clamp_min(1e-8))[mass>0].mean()+.03*delta.square().mean();assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();losses.append(loss.item())
        history.append(dict(epoch=epoch,loss=float(np.mean(losses))))
    return model,history
