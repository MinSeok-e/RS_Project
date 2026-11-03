"""Frequency-aware historical-query ranking, using only each fold's past counts."""
import torch
from torch.nn import functional as F


def frequency_ranking_loss(scores, labels, mask, idcg, objective, log_pop, power, negative_power=0., query_weights=None):
    positives=(labels>0)&mask;has_positive=positives.any(1)
    if not has_positive.any():return scores.sum()*0
    raw=torch.exp(-power*log_pop).clamp_min(1e-8)
    normalizer=(raw*positives).sum(1,keepdim=True)/positives.sum(1,keepdim=True).clamp_min(1)
    weights=(raw/normalizer.clamp_min(1e-8)).clamp(max=4.)
    if objective=='list_ce':
        adjusted=scores+negative_power*log_pop*(mask&~positives)
        logp=torch.log_softmax(adjusted.masked_fill(~mask,-1e4),dim=1)
        targets=labels*weights
        loss=-(logp*targets).sum(1)/targets.sum(1).clamp_min(1e-8)
    elif objective=='lambda20':
        with torch.no_grad():
            order=torch.argsort(scores,dim=1,descending=True,stable=True)
            ranks=torch.empty_like(order);ranks.scatter_(1,order,torch.arange(scores.shape[1],device=scores.device)[None,:].expand_as(order))
            discount=torch.where(ranks<20,1/torch.log2(ranks+2),0.)
            delta=(discount[:,:,None]-discount[:,None,:]).abs()/idcg[:,None,None]
            pairs=positives[:,:,None]&(~positives[:,None,:])&mask[:,None,:]
        difference=scores[:,:,None]-scores[:,None,:]
        loss=(F.softplus(-difference)*delta*pairs*weights[:,:,None]).sum((1,2))/mask.sum(1)
    else:raise ValueError('Unknown objective')
    if query_weights is not None:loss=loss*query_weights
    return loss[has_positive].mean()
