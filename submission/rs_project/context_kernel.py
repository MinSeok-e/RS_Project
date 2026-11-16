"""Selected prefix-context RBF experts with a quadratic personalized ranker."""
import numpy as np
import torch
from torch import nn
from .mapped_linear import MappedLinear,mapped


def anchors(context):
    with torch.no_grad():
        center=context.mean(0);distance=(context-center).square().sum(1);chosen=[];ix=int(distance.argmin());nearest=torch.full_like(distance,float('inf'))
        for _ in range(16):
            chosen.append(context[ix]);nearest=torch.minimum(nearest,(context-context[ix]).square().sum(1));ix=int(nearest.argmax())
        centers=torch.stack(chosen);dist=torch.cdist(centers,centers).square();width=dist[dist>0].median().clamp_min(.1)
    return centers,width


class ContextKernel(nn.Module):
    def __init__(self,nu,centers,width):
        super().__init__();self.core=MappedLinear(nu,'quadratic');self.experts=nn.Parameter(torch.zeros(16,96))
        self.register_buffer('centers',centers.clone());self.register_buffer('width',width.clone())
    def forward(self,x,mask,users,context):
        pred=self.core(x,mask,users,context);gate=(-torch.cdist(context,self.centers).square()/(2*self.width)).softmax(1)
        pred=pred+torch.einsum('qnf,qf->qn',mapped(x,'quadratic'),gate@self.experts)
        return pred.masked_fill(~mask,-1e4)
    def penalty(self):return self.core.penalty(dict(user_penalty=10.,context_penalty=1.))+self.experts.square().sum()


def predict(m,q):
    m.eval()
    with torch.no_grad():v=m(q['outer'],q['outer_mask'],torch.arange(q['shape'][0],device='cuda'),q['outer_context'])[q['outer_mask']].cpu().numpy()
    out=np.full(q['shape'],-1e6,np.float32);out[q['outer_users'],q['outer_items']]=v;return out


def fit(q,seed,epochs=100):
    torch.manual_seed(seed);centers,width=anchors(q['context']);m=ContextKernel(q['shape'][0],centers,width).cuda();opt=torch.optim.Adam(m.parameters(),lr=.01)
    valid=q['truth'].sum(1)>0;count=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,q['users'],valid.float());rng=np.random.default_rng(seed);b=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(b/b.mean(),device='cuda',dtype=torch.float32)
    w=boot[q['users']]*valid/count[q['users']].clamp_min(1);torch.testing.assert_close(torch.zeros_like(boot).scatter_add_(0,q['users'],w),boot*(count>0));target=q['truth']/q['truth'].sum(1,keepdim=True).clamp_min(1)
    for _ in range(epochs):
        pred=m(q['train'],q['mask'],q['users'],q['context']);per=-(pred.log_softmax(1)*target).sum(1);loss=(per*w).sum()/w.sum().clamp_min(1)+m.penalty()
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100,error_if_nonfinite=True);opt.step()
    return m,predict(m,q),float(loss.detach())
