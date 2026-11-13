"""Selected supervision, consistency, and rare-retrieval models for v43-v46."""
import gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .mapped_linear import MappedLinear
from .context_refit import linear_prediction
from .rare_candidate import top_mask

SUPERVISION = ['censor_later_positives', 'soft_later_targets', 'macro_ndcg_mass',
               'macro_independent_positive', 'temporal_jackknife']


def head_prediction(model, q):
    with torch.no_grad():
        values = model(q['outer'], q['outer_mask'],
                       torch.arange(q['shape'][0], device='cuda'), q['outer_context'])
    scores = np.full(q['shape'], -1e6, np.float32)
    scores[q['outer_users'], q['outer_items']] = values[q['outer_mask']].cpu().numpy()
    return scores


def fit_head(q, kind, seed, config, omitted_fold=None):
    if kind not in SUPERVISION + ['macro_consistency']:
        raise ValueError(kind)
    torch.manual_seed(seed)
    model = MappedLinear(q['shape'][0], 'quadratic').cuda()
    opt = torch.optim.Adam(model.parameters(), lr=config['lr'])
    y = q['truth']
    target = y + .25*q['later'] if kind == 'soft_later_targets' else y
    valid = target.sum(1) > 0
    if kind == 'temporal_jackknife':
        valid = valid & (q['fold_index'] != omitted_fold)
    mass = target.sum(1)
    raw = valid.float()
    if kind == 'macro_ndcg_mass':
        raw = raw*mass/q['idcg'].clamp_min(1e-6)
    counts = torch.zeros(q['shape'][0], device='cuda').scatter_add_(0,q['users'],raw)
    rng = np.random.default_rng(seed)
    boot = np.bincount(rng.integers(q['shape'][0], size=q['shape'][0]), minlength=q['shape'][0])
    boot = torch.tensor(boot/boot.mean(), device='cuda', dtype=torch.float32)
    weight = boot[q['users']]*raw/counts[q['users']].clamp_min(1e-8)
    torch.testing.assert_close(torch.zeros_like(boot).scatter_add_(0,q['users'],weight),boot*(counts>0))
    for epoch in range(config['epochs']):
        pred = model(q['train'],q['mask'],q['users'],q['context'])
        logits = pred.masked_fill(q['later'].bool(),-1e4) if kind=='censor_later_positives' else pred
        per = -(logits.log_softmax(1)*target).sum(1)/mass.clamp_min(1)
        if kind=='macro_independent_positive':
            negative=q['mask'] & ~y.bool()
            logneg=torch.logsumexp(pred.masked_fill(~negative,-1e4),1)
            ip=(F.softplus(logneg[:,None]-pred)*y).sum(1)/mass.clamp_min(1)
            per=.5*per+.5*ip
        loss=(per*weight).sum()/weight.sum().clamp_min(1)
        if kind=='macro_consistency':
            other=model(q['train']+torch.randn_like(q['train'])*.05,q['mask'],q['users'],q['context'])
            d=pred-other
            d=d-(d*q['mask']).sum(1,keepdim=True)/q['mask'].sum(1,keepdim=True)
            loss=loss+.1*(d.square()*q['mask']).sum()/q['mask'].sum()
        loss=loss+model.penalty(config)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'])
        opt.step()
    model.eval()
    return model,head_prediction(model,q),float(loss.detach())


def fit_bag(q,kind,config,out,reference=None):
    out.mkdir(parents=True,exist_ok=False)
    seeds=list(range(2020,2020+int(q['fold_index'].max())+1)) if kind=='temporal_jackknife' else config['seeds']
    bag,checks=[],[]
    for index,seed in enumerate(seeds):
        model,score,loss=fit_head(q,kind,seed,config,index if kind=='temporal_jackknife' else None)
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        check=dict(seed=seed,loss=loss,omitted_fold=index if kind=='temporal_jackknife' else None)
        if reference is not None:
            old=torch.load(Path(reference)/f'seed{seed}.pt',map_location='cpu',weights_only=False)
            old=old.get('state',old)
            if any(k.startswith('core.') for k in old):old={k.removeprefix('core.'):v for k,v in old.items() if k.startswith('core.')}
            for k,v in state.items():torch.testing.assert_close(v,old[k],atol=5e-6,rtol=1e-5)
            check['reference_max_weight_error']=max(float((state[k]-old[k]).abs().max()) for k in state)
        checkpoint=dict(state_dict=state,kind=kind,seed=seed,omitted_fold=check['omitted_fold'],config=config)
        torch.save(checkpoint,out/f'seed{seed}.pt')
        replay=MappedLinear(q['shape'][0],'quadratic').cuda()
        replay.load_state_dict(torch.load(out/f'seed{seed}.pt',map_location='cuda',weights_only=False)['state_dict'])
        np.testing.assert_array_equal(head_prediction(replay,q),score)
        check['checkpoint_prediction_exact']=True
        bag.append(score);checks.append(check)
        print('HEAD',kind,check,flush=True)
        del model,replay
        gc.collect();torch.cuda.empty_cache()
    return np.mean(bag,axis=0),checks


def rare_pool(signals,old,eligible,pop,kind):
    source={'neighbor_tail_expansion':'neighbor','graph_tail_expansion':'graph'}[kind]
    allowed=eligible & ~old & (pop[None]>=1) & (pop[None]<=5) & (signals[source]>0)
    return old | top_mask(signals[source],allowed,100)
