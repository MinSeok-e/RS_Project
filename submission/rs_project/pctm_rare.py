"""Fixed rare-PCTM feature extension; equal CE and focused-CE committee."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .confidence_anchor import confidence
from .cdf_rating import KINDS,MODES,Residual as Base,auxiliary

def focused_loss(pred,truth,mask):
    order=torch.argsort(pred.detach().masked_fill(~truth.bool(),-1e4),dim=1,descending=True,stable=True)[:,:20]
    selected=torch.zeros_like(truth,dtype=torch.bool).scatter_(1,order,True)&truth.bool()
    allowed=mask&(~truth.bool()|selected)
    lp=F.log_softmax(pred.masked_fill(~allowed,-1e4),1)
    return -(lp*selected).sum(1)/selected.sum(1).clamp_min(1)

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

def fit(q,teacher,parent,kind,seed,precision,epochs=60,objective="ce"):
    mode=MODES[kind];torch.manual_seed(seed);m=Residual(q['shape'][0],mode,parent).cuda();opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.001)
    valid=q['truth'].sum(1)>0;rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32);count=torch.zeros_like(boot).scatter_add_(0,q['users'],valid.float());w=boot[q['users']]*valid/count[q['users']].clamp_min(1)
    positive=q['truth'].bool();qid=torch.arange(len(positive),device='cuda')[:,None].expand_as(positive)[positive];ratings=q['rating'][positive];taskweights=nn.Parameter(torch.ones(2,device='cuda'));taskopt=torch.optim.Adam([taskweights],lr=.025);initial=None;trace=[]
    assert epochs%5==0
    names=names_for(m);history=[pack(m,names)];before=[history[0].clone()];slow=history[0].clone();gradients=[]
    def obj(per):return (per*w).sum()/w.sum().clamp_min(1)
    scale=None
    for ep in range(epochs):
        opt.param_groups[0]['lr']=.001*min((ep+1)/10,1)
        pred,delta,h=m(q['train'],q['mask'],q['users'],q['context'],True,teacher);ce=-(F.log_softmax(pred,dim=1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1)
        if objective == "focus":
            raw=focused_loss(pred,q['truth'],q['mask'])
            if scale is None:
                g0=torch.autograd.grad(obj(ce),pred,retain_graph=True)[0];g1=torch.autograd.grad(obj(raw),pred,retain_graph=True)[0];scale=float((g0.norm()/g1.norm().clamp_min(1e-12)).clamp(.01,100).detach());del g0,g1
            ce=.5*ce+.5*scale*raw
        primary=obj(ce+.1*(delta.square()*precision).sum(1)/q['mask'].sum(1));extra=primary.new_zeros(())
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
        entry['fixed_ranking_loss_scale']=scale
        trace.append(entry);before.append(pack(m,names))
        if (ep+1)%5==0:slow=lookahead(m,names,slow)
        history.append(pack(m,names))
    for k,v in m.parent.state_dict().items():torch.testing.assert_close(v,parent[k].to(v.device),atol=0,rtol=0)
    install(m,names,slow)
    m.lookahead_trace=dict(names=names,trajectory=torch.stack(history),before_sync=torch.stack(before),slow=slow,gradients=torch.stack(gradients))
    m.balance_trace=trace;m.balance_initial=None if initial is None else initial.cpu();return m,float(loss.detach())

class Residual(Base):
    def __init__(self,nu,mode,parent):
        super().__init__(nu,mode,parent)
        self.extra=nn.Linear(3,16,bias=False)
        nn.init.zeros_(self.extra.weight)
    def forward(self,x,mask,users,ctx,bundle=False,teacher=None):
        old=x[...,:48];extra=x[...,48:];assert extra.shape[-1]==3
        if teacher is None:teacher=self.parent(old,mask,users,ctx)
        n=mask.sum(1,keepdim=True);center=(teacher-(teacher*mask).sum(1,keepdim=True)/n)*mask;std=(center.square().sum(1,keepdim=True)/n).sqrt().clamp_min(.001);z=torch.cat([old,(center/std)[:,:,None]],-1)
        a=self.embed(z)+self.context(ctx)[:,None]+self.extra(extra);h=F.elu(self.mix(F.elu(a)));delta=self.output(h).squeeze(-1);delta=(delta-(delta*mask).sum(1,keepdim=True)/n)*mask;score=(teacher+delta).masked_fill(~mask,-1e4)
        return (score,delta,h) if bundle else score

def sensitivity(m,x,mask,ctx,teacher):
    n=mask.sum(1,keepdim=True);center=(teacher-(teacher*mask).sum(1,keepdim=True)/n)*mask;std=(center.square().sum(1,keepdim=True)/n).sqrt().clamp_min(.001);z=torch.cat([x[...,:48],(center/std)[:,:,None]],-1)
    a=m.embed(z)+m.context(ctx)[:,None]+m.extra(x[...,48:]);b=m.mix(F.elu(a));da=torch.exp(a.clamp_max(0));db=torch.exp(b.clamp_max(0));j=((db*m.output.weight)@m.mix.weight*da)@torch.cat([m.embed.weight,m.extra.weight],1)
    return (j.square().sum(-1)*mask).sum(1)/n[:,0]
