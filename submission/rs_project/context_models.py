"""Fixed context-conditioned linear and field-separated FM ranking heads."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DESCRIPTORS=['log_history','rating_mean','rating_std','liked4_fraction','disliked2_fraction','log_pop_mean','log_pop_std','rare5_fraction','popular50_fraction','recent_rating_mean','recent_rating_drift','recent_log_pop_mean','recent_log_pop_drift','log_history_squared']

def descriptors(ctx):
    pop=ctx.x.sum(0);result=[]
    for u,h in enumerate(ctx.histories):
        rows=ctx.data.train_rows[ctx.data.users[ctx.data.train_rows]==u];r=ctx.data.ratings[rows];lp=np.log1p(pop[h]);n=max(1,int(np.ceil(len(h)*.25)))
        result.append([np.log1p(len(h)),r.mean(),r.std(),(r>=4).mean(),(r<=2).mean(),lp.mean(),lp.std(),(pop[h]<=5).mean(),(pop[h]>=50).mean(),r[-n:].mean(),r[-n:].mean()-r.mean(),lp[-n:].mean(),lp[-n:].mean()-lp.mean(),np.log1p(len(h))**2])
    return np.asarray(result,np.float32)

class ContextLinear(nn.Module):
    def __init__(self,n_users,n_features,n_context,conditioned):
        super().__init__();self.global_weight=nn.Parameter(torch.zeros(n_features));self.user_weight=nn.Parameter(torch.zeros(n_users,n_features));self.conditioned=conditioned
        if conditioned:self.context_weight=nn.Parameter(torch.zeros(n_context,n_features))
    def forward(self,x,mask,users,context):
        weight=self.global_weight[None]+self.user_weight[users]
        if self.conditioned:weight=weight+context@self.context_weight
        return torch.einsum('qnf,qf->qn',x,weight).masked_fill(~mask,-1e4)
    def penalty(self,c):
        loss=.001*self.global_weight.square().sum()+c['user_penalty']*self.user_weight.square().sum(1).mean()
        if self.conditioned:loss=loss+c['context_penalty']*self.context_weight.square().sum()
        return loss

def loss_fn(score,truth,mask,rating,power,objective):
    target=truth if not power else truth*(rating/5).pow(power);mass=target.sum(1);valid=mass>0
    if objective=='list_ce':loss=-(F.log_softmax(score,dim=1)*target).sum(1)/mass.clamp_min(1e-8)
    else:
        negative=mask&~truth.bool();logneg=torch.logsumexp(score.masked_fill(~negative,-1e4),dim=1)
        loss=(F.softplus(logneg[:,None]-score)*target).sum(1)/mass.clamp_min(1e-8)
    return loss[valid].mean()

class FactorizationRanker(nn.Module):
 def __init__(self,n_features,groups,rank=16,field_separated=False):
  super().__init__();self.linear=nn.Parameter(torch.zeros(n_features));self.factors=nn.Parameter(torch.empty(n_features,rank));nn.init.normal_(self.factors,std=.02)
  self.groups=groups;self.field_separated=field_separated
 def forward(self,x,mask):
  x=x.clamp(-5,5);projection=x@self.factors
  if self.field_separated:
   subtract=sum((x[:,:,cols]@self.factors[cols]).square().sum(-1) for cols in self.groups)
  else:subtract=x.square()@self.factors.square().sum(-1)
  return (x@self.linear+.5*(projection.square().sum(-1)-subtract)).masked_fill(~mask,-1e4)

def independent_loss(pred,truth,mask):
 mass=truth.sum(1);valid=mass>0
 logneg=torch.logsumexp(pred.masked_fill(truth.bool()|~mask,-1e4),dim=1)
 return ((F.softplus(logneg[:,None]-pred)*truth).sum(1)/mass.clamp_min(1))[valid].mean()
