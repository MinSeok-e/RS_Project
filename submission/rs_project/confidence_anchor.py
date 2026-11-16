"""Contractive residuals anchored by historical bootstrap teacher agreement."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .cdf_rating import KINDS,MODES,Residual,auxiliary,raw_jacobian,sensitivity

def confidence(teachers,mask):
    count=mask.sum(1,keepdim=True);center=(teachers-(teachers*mask).sum(2,keepdim=True)/count[None])*mask
    var=center.var(0,unbiased=False);scale=(var*mask).sum(1,keepdim=True)/count
    p=(1+var/scale.clamp_min(1e-8)).reciprocal()*mask
    return p/((p*mask).sum(1,keepdim=True)/count).clamp_min(1e-8)

def fit(q,teacher,parent,kind,seed,precision,epochs=60):
    mode=MODES[kind];torch.manual_seed(seed);m=Residual(q['shape'][0],mode,parent).cuda();opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.001)
    valid=q['truth'].sum(1)>0;rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32);count=torch.zeros_like(boot).scatter_add_(0,q['users'],valid.float());w=boot[q['users']]*valid/count[q['users']].clamp_min(1)
    positive=q['truth'].bool();qid=torch.arange(len(positive),device='cuda')[:,None].expand_as(positive)[positive];ratings=q['rating'][positive]
    def obj(per):return (per*w).sum()/w.sum().clamp_min(1)
    for _ in range(epochs):
        pred,delta,h=m(q['train'],q['mask'],q['users'],q['context'],True,teacher);ce=-(F.log_softmax(pred,dim=1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1);primary=obj(ce+.1*(delta.square()*precision).sum(1)/q['mask'].sum(1));extra=primary.new_zeros(())
        if mode!='binary_control':
            per=auxiliary(m.aux(h[positive]),ratings,mode);ap=torch.zeros(len(positive),device='cuda').scatter_add_(0,qid,per)/q['truth'].sum(1).clamp_min(1);extra=obj(ap)
        jac=obj(sensitivity(m,q['train'],q['mask'],q['context'],teacher));loss=primary+extra+m.penalty()+.1*jac;assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    for k,v in m.parent.state_dict().items():torch.testing.assert_close(v,parent[k].to(v.device),atol=0,rtol=0)
    return m,float(loss.detach())
