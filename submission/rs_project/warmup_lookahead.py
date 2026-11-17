"""Ten-step linear Adam warmup plus Lookahead on GradNorm residuals.
Zhang et al., NeurIPS2019: https://arxiv.org/abs/1907.08610
Only trainable network weights are interpolated; task weights and Adam moments
retain their original update rules. The frozen parent is never interpolated.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .confidence_anchor import confidence
from .cdf_rating import KINDS,MODES,Residual,auxiliary,raw_jacobian,sensitivity

def names_for(m):return [n for n,p in m.named_parameters() if p.requires_grad]
def pack(m,names):return torch.cat([m.get_parameter(n).detach().reshape(-1).cpu() for n in names])
@torch.no_grad()
def install(m,names,values):
    offset=0
    for n in names:
        p=m.get_parameter(n);size=p.numel();p.copy_(values[offset:offset+size].view_as(p));offset+=size
    assert offset==values.numel()
@torch.no_grad()
def lookahead(m,names,slow):
    fast=pack(m,names);new=fast.mul(.5).add(slow,alpha=.5);install(m,names,new);return new

def norm_objective(weights,base_norms,losses,initial,alpha=1.5):
    rate=losses.detach()/initial.clamp_min(1e-12);rate=rate/rate.mean().clamp_min(1e-12);norms=weights*base_norms.detach();target=(norms.mean()*rate.pow(alpha)).detach();return (norms-target).abs().sum()

def fit(q,teacher,parent,kind,seed,precision,epochs=60):
    mode=MODES[kind];torch.manual_seed(seed);m=Residual(q['shape'][0],mode,parent).cuda();opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.001)
    valid=q['truth'].sum(1)>0;rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32);count=torch.zeros_like(boot).scatter_add_(0,q['users'],valid.float());w=boot[q['users']]*valid/count[q['users']].clamp_min(1)
    positive=q['truth'].bool();qid=torch.arange(len(positive),device='cuda')[:,None].expand_as(positive)[positive];ratings=q['rating'][positive];taskweights=nn.Parameter(torch.ones(2,device='cuda'));taskopt=torch.optim.Adam([taskweights],lr=.025);initial=None;trace=[]
    assert epochs%5==0
    names=names_for(m);history=[pack(m,names)];before=[history[0].clone()];slow=history[0].clone();gradients=[]
    def obj(per):return (per*w).sum()/w.sum().clamp_min(1)
    for ep in range(epochs):
        opt.param_groups[0]['lr']=.001*min((ep+1)/10,1)
        pred,delta,h=m(q['train'],q['mask'],q['users'],q['context'],True,teacher);ce=-(F.log_softmax(pred,dim=1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1);primary=obj(ce+.1*(delta.square()*precision).sum(1)/q['mask'].sum(1));extra=primary.new_zeros(())
        if mode!='binary_control':
            per=auxiliary(m.aux(h[positive]),ratings,mode);ap=torch.zeros(len(positive),device='cuda').scatter_add_(0,qid,per)/q['truth'].sum(1).clamp_min(1);extra=obj(ap)
        if mode=='binary_control':mainloss=primary+extra;entry=dict(epoch=ep+1,weights=[1.,1.]);weightloss=None
        else:
            rank=obj(ce);norms=torch.stack([torch.autograd.grad(v,m.mix.weight,retain_graph=True)[0].detach().norm() for v in [rank,extra]]);values=torch.stack([rank,extra]).detach()
            if initial is None:initial=values.clone()
            used=taskweights.detach().clone();mainloss=primary+(used[0]-1)*rank+used[1]*extra;weightloss=norm_objective(taskweights,norms,values,initial);entry=dict(epoch=ep+1,weights=used.tolist(),base_norms=norms.tolist(),task_losses=values.tolist())
        jac=obj(sensitivity(m,q['train'],q['mask'],q['context'],teacher));loss=mainloss+m.penalty()+.1*jac;assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100)
        missing=[n for n in names if m.get_parameter(n).grad is None];assert not missing or (mode=='binary_control' and all(n.startswith('aux.') for n in missing))
        gradients.append(torch.cat([(m.get_parameter(n).grad.detach() if m.get_parameter(n).grad is not None else torch.zeros_like(m.get_parameter(n))).reshape(-1).cpu() for n in names]));opt.step()
        if weightloss is not None:
            taskopt.zero_grad();weightloss.backward();taskopt.step()
            with torch.no_grad():taskweights.clamp_(min=1e-3);taskweights.mul_(2/taskweights.sum())
            entry.update(next_weights=taskweights.detach().tolist(),balancing_loss=float(weightloss.detach()))
        trace.append(entry);before.append(pack(m,names))
        if (ep+1)%5==0:slow=lookahead(m,names,slow)
        history.append(pack(m,names))
    for k,v in m.parent.state_dict().items():torch.testing.assert_close(v,parent[k].to(v.device),atol=0,rtol=0)
    install(m,names,slow)
    m.lookahead_trace=dict(names=names,trajectory=torch.stack(history),before_sync=torch.stack(before),slow=slow,gradients=torch.stack(gradients))
    m.balance_trace=trace;m.balance_initial=None if initial is None else initial.cpu();return m,float(loss.detach())
