"""Fixed selected future-linear teacher and its three score views."""
import numpy as np
import torch
from .filter_sequence import sample_prefixes, configured_prefix_batch
from .linear_future import ease_weights, weighted_prefix_matrix, independent_positive_loss
from .adaptive_linear_context import context_matrix, column_anchor_weights, rating_histories

def fit_teacher(ctx,c,epochs,seed=2020):
    assert not len(ctx.data.valid_rows)
    active=np.flatnonzero(ctx.active);remap=np.full(ctx.x.shape[1],-1,np.int64);remap[active]=np.arange(len(active));histories=[remap[h] for h in ctx.histories];lengths=np.array(list(map(len,histories)))
    ratings=rating_histories(ctx)
    initial=ease_weights(ctx.x[:,active],c['regularization']);times=np.full((len(histories),len(active)),-1,np.int32)
    for u,h in enumerate(histories):times[u,h]=np.arange(len(h))
    times=torch.as_tensor(times,device='cuda');columns=torch.arange(len(active),device='cuda');torch.manual_seed(seed);rng=np.random.default_rng(seed)
    reference=torch.as_tensor(initial*c['initial_scale'],device='cuda');weight=torch.nn.Parameter(reference.clone());opt=torch.optim.Adam([weight],lr=c['lr'])
    anchor_weights=column_anchor_weights(torch.as_tensor(ctx.x[:,active].sum(0),device='cuda'),c.get('anchor_frequency_power',0.))
    for epoch in range(1,epochs+1):
        users,ends=sample_prefixes(lengths,c,rng);_,targets=configured_prefix_batch(histories,users,ends,c);inputs=context_matrix(histories,users,ends,len(active),c,ratings)
        for begin in range(0,len(users),256):
            u=torch.as_tensor(users[begin:begin+256],device='cuda');end=torch.as_tensor(ends[begin:begin+256],device='cuda');allowed=~((times[u]>=0)&(times[u]<end[:,None]));xx=torch.as_tensor(inputs[begin:begin+256],device='cuda')
            wanted=torch.as_tensor(targets[begin:begin+256],device='cuda');valid=wanted>0;idx=(wanted-1).clamp_min(0);labels=torch.zeros_like(allowed);rr,cc=torch.where(valid);labels[rr,idx[rr,cc]]=True
            assert allowed[labels].all();logits=(xx@weight).masked_fill(~allowed,-1e4)
            if c['objective']=='independent_ce':loss=independent_positive_loss(logits,labels,allowed)
            else:loss=-(torch.log_softmax(logits,dim=1).masked_fill(~labels,0).sum(1)/labels.sum(1)).mean()
            total=loss+c['anchor']*((weight-reference).square()*anchor_weights[None,:]).sum()/len(active);assert torch.isfinite(total)
            opt.zero_grad(set_to_none=True);total.backward();torch.nn.utils.clip_grad_norm_([weight],5,error_if_nonfinite=True);opt.step()
            with torch.no_grad():weight[columns,columns]=0
        if epoch%100==0:print('EPOCH '+str(epoch),flush=True)
    result=weight.detach().cpu();del weight,opt,reference;torch.cuda.empty_cache();return result,active


def views(ctx,weight,active,half,config=None):
    remap=np.full(ctx.x.shape[1],-1,np.int64);remap[active]=np.arange(len(active));histories=[remap[h] for h in ctx.histories];lengths=np.array(list(map(len,histories)));out={};w=weight.cuda()
    with torch.no_grad():
        for name,h in [('selected',half),('all',0),('recent5',5)]:
            q=(context_matrix(histories,np.arange(len(histories)),lengths,len(active),config,rating_histories(ctx)) if name=='selected' and config is not None else weighted_prefix_matrix(histories,np.arange(len(histories)),lengths,len(active),h));v=(torch.as_tensor(q,device='cuda')@w).cpu().numpy();score=np.full(ctx.x.shape,-1e6,np.float32);score[:,active]=v;out[name]=score
    return out
