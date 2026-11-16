"""Contractive OOF residual with a ten-class cumulative rating probability loss."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .oof_rating_residual import Residual as Base,auxiliary as binary_auxiliary
from .contractive_rating import raw_jacobian,sensitivity
KINDS=['oof_binary','oof_rating4','categorical_crps']
MODES=dict(oof_binary='binary_control',oof_rating4='aux_rating4',categorical_crps='categorical_crps')
class Residual(Base):
    def __init__(self,nu,mode,parent):
        super().__init__(nu,mode,parent)
        if mode=='categorical_crps':self.aux=nn.Linear(16,10)

def auxiliary(logits,rating,mode):
    if mode!='categorical_crps':return binary_auxiliary(logits,rating,mode)
    cls=(rating*10).round().long()-1;j=torch.arange(9,device=rating.device)[None]
    return 2*(logits.softmax(1).cumsum(1)[:,:9]-(cls[:,None]<=j).to(logits.dtype)).square().mean(1)
def fit(q,teacher,parent,kind,seed,epochs=60):
    mode=MODES[kind];torch.manual_seed(seed);m=Residual(q['shape'][0],mode,parent).cuda();opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.001)
    valid=q['truth'].sum(1)>0;rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32);count=torch.zeros_like(boot).scatter_add_(0,q['users'],valid.float());w=boot[q['users']]*valid/count[q['users']].clamp_min(1)
    positive=q['truth'].bool();qid=torch.arange(len(positive),device='cuda')[:,None].expand_as(positive)[positive];ratings=q['rating'][positive]
    def obj(per):return (per*w).sum()/w.sum().clamp_min(1)
    for _ in range(epochs):
        pred,delta,h=m(q['train'],q['mask'],q['users'],q['context'],True,teacher);ce=-(F.log_softmax(pred,dim=1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1);primary=obj(ce+.1*delta.square().sum(1)/q['mask'].sum(1));extra=primary.new_zeros(())
        if mode!='binary_control':
            per=auxiliary(m.aux(h[positive]),ratings,mode);ap=torch.zeros(len(positive),device='cuda').scatter_add_(0,qid,per)/q['truth'].sum(1).clamp_min(1);extra=obj(ap)
        jac=obj(sensitivity(m,q['train'],q['mask'],q['context'],teacher));loss=primary+extra+m.penalty()+.1*jac;assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    for k,v in m.parent.state_dict().items():torch.testing.assert_close(v,parent[k].to(v.device),atol=0,rtol=0)
    return m,float(loss.detach())
