"""Selected history/rating/support heads and the two submitted rare objectives."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .mapped_linear import MappedLinear,mapped
from .rare_candidate import Student,rr,top_mask

KINDS=['history_group_dro','history_three_experts','rating_two_channel','rating_stratified_ce','support_stratified_ce']


def stratified_target(y,group,n):
    parts=torch.stack([y*(group==j) for j in range(n)],1)
    mass=parts.sum(-1,keepdim=True);present=(mass>0).sum(1).clamp_min(1)
    balanced=(parts/mass.clamp_min(1)).sum(1)/present
    return .5*y/y.sum(1,keepdim=True).clamp_min(1)+.5*balanced


class SegmentedHead(nn.Module):
    def __init__(self,nu,kind):
        super().__init__()
        if kind not in KINDS:raise ValueError(kind)
        self.kind=kind;self.core=MappedLinear(nu,'quadratic')
        if kind=='history_three_experts':self.experts=nn.Parameter(torch.zeros(3,96))
        if kind=='rating_two_channel':
            self.delta_global=nn.Parameter(torch.zeros(96));self.delta_context=nn.Parameter(torch.zeros(14,96))
    def forward(self,x,mask,users,ctx,history,prior,channels=False):
        pred=self.core(x,mask,users,ctx)
        if self.kind=='history_three_experts':
            centers=torch.tensor([20.,80.,300.],device=x.device)
            gate=(-(history.log1p()[:,None]-centers.log1p())**2/(2*.8**2)).softmax(1)
            pred=pred+torch.einsum('qnf,qf->qn',mapped(x,'quadratic'),gate@self.experts)
        if self.kind=='rating_two_channel':
            delta=torch.einsum('qnf,qf->qn',mapped(x,'quadratic'),self.delta_global[None]+ctx@self.delta_context)
            logits=torch.stack([pred+delta,pred-delta],1).masked_fill(~mask[:,None],-1e4)
            prior=prior.clamp(1e-4,1-1e-4)
            mix=torch.logsumexp(logits.log_softmax(-1)+torch.stack([prior.log(),torch.log1p(-prior)],1)[:,:,None],1)
            return (mix,logits) if channels else mix
        return pred.masked_fill(~mask,-1e4)
    def penalty(self,c):
        p=self.core.penalty(c)
        if self.kind=='history_three_experts':p=p+self.experts.square().sum()
        if self.kind=='rating_two_channel':p=p+.01*self.delta_global.square().sum()+self.delta_context.square().sum()
        return p


def head_predict(model,q):
    model.eval()
    with torch.no_grad():
        values=model(q['outer'],q['outer_mask'],torch.arange(q['shape'][0],device='cuda'),q['outer_context'],q['outer_history'],q['outer_prior'])
    scores=np.full(q['shape'],-1e6,np.float32)
    scores[q['outer_users'],q['outer_items']]=values[q['outer_mask']].cpu().numpy()
    return scores


def fit_segmented(q,kind,seed,c):
    torch.manual_seed(seed);m=SegmentedHead(q['shape'][0],kind).cuda();opt=torch.optim.Adam(m.parameters(),lr=c['lr'])
    y=q['truth'];mass=y.sum(1);valid=mass>0
    counts=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,q['users'],valid.float())
    rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32)
    w=boot[q['users']]*valid/counts[q['users']].clamp_min(1)
    torch.testing.assert_close(torch.zeros_like(boot).scatter_add_(0,q['users'],w),boot*(counts>0))
    target=y/mass[:,None].clamp_min(1)
    if kind=='rating_stratified_ce':target=stratified_target(y,torch.bucketize(q['rating'],torch.tensor([.5,.7],device='cuda'),right=False),3)
    if kind=='support_stratified_ce':target=stratified_target(y,torch.bucketize(q['pop'],torch.tensor([5.,20.,50.],device='cuda'),right=False),4)
    group=q['history_group'];dro=torch.ones(5,device='cuda')/5
    if kind=='history_group_dro':
        refce=-(q['oof_teacher'].log_softmax(1)*y).sum(1)/mass.clamp_min(1)
        refmeans=torch.stack([(refce*w*(group==j)).sum()/(w*(group==j)).sum().clamp_min(1e-8) for j in range(5)]).clamp_min(.1)
    for epoch in range(c['epochs']):
        value=m(q['train'],q['mask'],q['users'],q['context'],q['history'],q['prior'],channels=kind=='rating_two_channel')
        pred=value[0] if kind=='rating_two_channel' else value
        per=-(pred.log_softmax(1)*target).sum(1)
        if kind=='rating_two_channel':
            low=y*(q['rating']<=.5);other=y-low
            conditional=-(value[1].log_softmax(-1)*torch.stack([low,other],1)).sum((1,2))/mass.clamp_min(1)
            per=.5*per+.5*conditional
        weight=w
        if kind=='history_group_dro':
            relative=torch.stack([(per.detach()*w*(group==j)).sum()/(w*(group==j)).sum().clamp_min(1e-8) for j in range(5)])/refmeans
            dro=(dro*torch.exp(.03*(relative-relative.mean()))).clamp_min(.05);dro=dro/dro.sum();weight=w*dro[group]*5
        loss=(per*weight).sum()/weight.sum().clamp_min(1)+m.penalty(c)
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),c['gradient_clip']);opt.step()
    return m,head_predict(m,q),float(loss.detach())


def fused_pool(raw,old,eligible,pop):
    tail=eligible&(pop[None]>=1)&(pop[None]<=5)
    fused=sum(rr(raw[k],tail) for k in ['ease','neighbor','graph'])/3
    supported=(raw['ease']>0)|(raw['neighbor']>0)|(raw['graph']>0)
    return old|top_mask(fused,tail&~old&supported,100)


def rare_combine(student,b):
    score=torch.where(b['old'],b['teacher'],student)
    rare=b['old']&(b['pop']>=1)&(b['pop']<=5)
    return torch.where(rare,.5*b['teacher']+.5*student,score).masked_fill(~b['pool'],-1e4)


def rare_predict(model,b):
    model.eval()
    with torch.no_grad():return rare_combine(model(b['phi'],b['users'],b['context']),b).cpu().numpy()


def fit_rare(q,kind,seed,epochs):
    if kind not in ['union_rare_weight','union_boundary_ranking']:raise ValueError(kind)
    torch.manual_seed(seed);m=Student(q['shape'][0],q['init']);opt=torch.optim.Adam(m.parameters(),lr=.01)
    b=q['train'];mask=b['pool'];truth=b['truth']*mask;rare=(b['pop']>=1)&(b['pop']<=5)
    target=truth*torch.where(rare,2.,1.) if kind=='union_rare_weight' else truth;valid=truth.sum(1)>0
    rng=np.random.default_rng(seed);cnt=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);cnt=cnt/cnt.mean()
    vc=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,b['users'],valid.float());weight=torch.tensor(cnt,dtype=torch.float32,device='cuda')[b['users']]*valid/vc[b['users']].clamp_min(1)
    for epoch in range(epochs):
        student=m(b['phi'],b['users'],b['context']);score=rare_combine(student,b)
        ce=-(F.log_softmax(score,1)*target).sum(1)/target.sum(1).clamp_min(1)
        if kind=='union_boundary_ranking':
            pos=truth.bool()&rare;neg=mask&~truth.bool();values,ix=score.masked_fill(~neg,-1e4).topk(20,1);ok=neg.gather(1,ix);pair=torch.zeros_like(ce)
            for j in range(20):pair+=(F.softplus(values[:,j,None]-score)*pos*ok[:,j,None]).sum(1)/pos.sum(1).clamp_min(1)
            ce=ce+.2*pair/20
        mse=((student-b['teacher']).square()*b['old']).sum(1)/b['old'].sum(1).clamp_min(1)
        loss=((ce+.1*mse)*weight).sum()/weight.sum().clamp_min(1)+m.penalty()
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    return m,rare_predict(m,q['outer']),float(loss.detach())
