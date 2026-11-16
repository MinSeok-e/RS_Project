"""Ranking head training for the observable submission-user population."""
import numpy as np
import torch
from .mapped_linear import MappedLinear
KINDS=['served_only','served_support25','served_shared_adapt']

def fit(q,served,kind,seed,parent=None):
    assert kind in KINDS;torch.manual_seed(seed);m=MappedLinear(q['shape'][0],'quadratic').cuda();prior=None
    if kind=='served_shared_adapt':
        assert parent is not None;m.load_state_dict(parent);m.user_weight.requires_grad_(False);prior={k:v.detach().clone() for k,v in m.named_parameters() if v.requires_grad}
    opt=torch.optim.Adam([v for v in m.parameters() if v.requires_grad],lr=.001 if prior else .01)
    valid=q['truth'].sum(1)>0;rng=np.random.default_rng(seed);counts=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(counts/counts.mean(),device='cuda',dtype=torch.float32);queries=torch.zeros_like(boot).scatter_add_(0,q['users'],valid.float());w=boot[q['users']]*valid/queries[q['users']].clamp_min(1);member=torch.tensor(served,device='cuda')[q['users']];w=w*torch.where(member,1.,.25 if kind=='served_support25' else 0.)
    for _ in range(20 if prior else 100):
        pred=m(q['train'],q['mask'],q['users'],q['context']);per=-(pred.log_softmax(1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1);loss=(per*w).sum()/w.sum().clamp_min(1)+m.penalty(dict(user_penalty=10,context_penalty=1))
        if prior:loss=loss+.1*sum((v-prior[k]).square().sum() for k,v in m.named_parameters() if v.requires_grad)
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    return m,float(loss.detach())

@torch.no_grad()
def predict(m,q):
    m.eval();v=m(q['outer'],q['outer_mask'],torch.arange(q['shape'][0],device='cuda'),q['outer_context'])[q['outer_mask']].cpu().numpy();s=np.full(q['shape'],-1e6,np.float32);s[q['outer_users'],q['outer_items']]=v;return s
