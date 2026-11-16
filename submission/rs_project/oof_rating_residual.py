"""Fold-excluded teacher inputs and positive-only auxiliary rating heads."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .mapped_linear import MappedLinear
KINDS=['oof_binary','oof_rating4','oof_ordinal9']
MODES=dict(oof_binary='binary_control',oof_rating4='aux_rating4',oof_ordinal9='aux_ordinal9')
class Residual(nn.Module):
    def __init__(self,nu,mode,parent):
        super().__init__();self.mode=mode
        self.parent=MappedLinear(nu,'quadratic');self.parent.load_state_dict(parent);self.parent.requires_grad_(False)
        self.embed=nn.Linear(49,16);self.context=nn.Linear(14,16,bias=False);self.mix=nn.Linear(16,16);self.output=nn.Linear(16,1);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias);self.aux=nn.Linear(16,1 if mode=='aux_rating4' else 9)
    def forward(self,x,mask,users,ctx,bundle=False,teacher=None):
        if teacher is None:teacher=self.parent(x,mask,users,ctx)
        count=mask.sum(1,keepdim=True);mean=(teacher*mask).sum(1,keepdim=True)/count;centered=(teacher-mean)*mask;std=(centered.square().sum(1,keepdim=True)/count).sqrt().clamp_min(.001);z=torch.cat([x,(centered/std)[:,:,None]],-1);h=F.elu(self.embed(z)+self.context(ctx)[:,None]);h=F.elu(self.mix(h));delta=self.output(h).squeeze(-1);delta=(delta-(delta*mask).sum(1,keepdim=True)/count)*mask;score=(teacher+delta).masked_fill(~mask,-1e4);return (score,delta,h) if bundle else score
    def penalty(self):
        return .0001*sum(v.square().sum() for k,v in self.named_parameters() if not k.startswith('parent.') and (self.mode!='binary_control' or not k.startswith('aux.')))
def auxiliary(logit,rating,mode):
    target=(rating[:,None]>=.8).float() if mode=='aux_rating4' else (rating[:,None]>torch.arange(1,10,device=rating.device)[None]/10).float()
    return F.binary_cross_entropy_with_logits(logit,target,reduction='none').mean(1)
def fit(q,teacher,parent,kind,seed,epochs=60):
    mode=MODES[kind];torch.manual_seed(seed);m=Residual(q['shape'][0],mode,parent).cuda();opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.001)
    valid=q['truth'].sum(1)>0;rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32);count=torch.zeros_like(boot).scatter_add_(0,q['users'],valid.float());w=boot[q['users']]*valid/count[q['users']].clamp_min(1)
    positive=q['truth'].bool();qid=torch.arange(len(positive),device='cuda')[:,None].expand_as(positive)[positive];ratings=q['rating'][positive]
    def obj(per):return (per*w).sum()/w.sum().clamp_min(1)
    for _ in range(epochs):
        pred,delta,h=m(q['train'],q['mask'],q['users'],q['context'],True,teacher);ce=-(F.log_softmax(pred,dim=1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1);primary=obj(ce+.1*delta.square().sum(1)/q['mask'].sum(1));extra=primary.new_zeros(())
        if mode!='binary_control':
            per=auxiliary(m.aux(h[positive]),ratings,mode);ap=torch.zeros(len(positive),device='cuda').scatter_add_(0,qid,per)/q['truth'].sum(1).clamp_min(1);extra=obj(ap)
        loss=primary+extra+m.penalty();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    for k,v in m.parent.state_dict().items():torch.testing.assert_close(v,parent[k].to(v.device),atol=0,rtol=0)
    return m,float(loss.detach())
