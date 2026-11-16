"""Selected exact future ridge, frozen rare correction and candidate extension."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .ensemble import transform
from .rare_candidate import rr,top_mask,candidate_pools,features,phi,Student

def binary(histories,n):
    x=np.zeros((len(histories),n),np.float32)
    for u,h in enumerate(histories):x[u,h]=1
    return x

def ease_weights(x,reg=300.,state=None):
    if state is None:
        a=torch.linalg.solve(x@x.T+reg*torch.eye(len(x),device=x.device,dtype=x.dtype),x);diag=(1-(x*a).sum(0))/reg;state=dict(a=a.cpu(),diag=diag.cpu(),reg=reg)
    a=state['a'].to(x.device);diag=state['diag'].to(x.device);b=(x.T@a)/(reg*diag[None]);b.diagonal().zero_();return b,state

def future_examples(h,n):
    ins=[];outs=[]
    for frac in [.4,.6,.8]:
        past=[a[:max(1,int(np.floor(len(a)*frac+1e-9)))] for a in h];target=[a[len(b):min(len(a),len(b)+max(1,int(math.ceil(len(b)*.25))))] for a,b in zip(h,past)];z=binary(past,n);y=binary(target,n);assert not (z*y).any() and (y.sum(1)>0).all();assert all(set(a).issubset(set(b)) for a,b in zip(target,h));ins.append(z);outs.append(y)
    return np.concatenate(ins).astype(np.float64)*(1/math.sqrt(3)),np.concatenate(outs).astype(np.float64)*(1/math.sqrt(3))

def fit_future(x,h,reg=300.):
    zz,yy=future_examples(h,x.shape[1]);z=torch.tensor(zz,device=x.device);y=torch.tensor(yy,device=x.device);b,base=ease_weights(x,reg);chol=torch.linalg.cholesky(z@z.T+reg*torch.eye(len(z),device=x.device,dtype=x.dtype));a=torch.cholesky_solve(z,chol);d=torch.cholesky_solve(y,chol);p=a@b;pdiag=(1-(z*a).sum(0))/reg
    return dict(z=z.cpu(),a=a.cpu(),dual_y=d.cpu(),dual_prior=p.cpu(),pdiag=pdiag.cpu(),base=base,reg=reg)

def predict_future(x,state):
    z=state['z'].to(x.device);a=state['a'].to(x.device);d=state['dual_y'].to(x.device)-state['dual_prior'].to(x.device);b,_=ease_weights(x,state['reg'],state['base']);gamma=(z*d).sum(0)/state['pdiag'].to(x.device);cross=x@z.T
    return (x@b)+cross@d-(x-cross@a)/state['reg']*gamma[None]

def correction_features(score,eligible,users,items):
    return np.stack([transform(score,eligible,'rrf')[users,items],transform(score,eligible,'zscore')[users,items]],1)

class RareCorrection(nn.Module):
    def __init__(self):
        super().__init__();self.global_extra=nn.Parameter(torch.zeros(2));self.context_extra=nn.Parameter(torch.zeros(14,2))
    def forward(self,e,ctx,pop):
        w=self.global_extra[None]+ctx@self.context_extra;return torch.einsum('qnd,qd->qn',e,w)*((pop>=1)&(pop<=5))
    def penalty(self):return .001*self.global_extra.square().sum()+self.context_extra.square().sum()

def fit_correction(q,t,seed,epochs=100):
    torch.manual_seed(seed);m=RareCorrection().cuda();opt=torch.optim.Adam(m.parameters(),lr=.01);valid=q['truth'].sum(1)>0;cnt=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,q['users'],valid.float());rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);w=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32)[q['users']]*valid/cnt[q['users']].clamp_min(1)
    for _ in range(epochs):
        pred=(t+m(q['extra'],q['context'],q['new_pop'])).masked_fill(~q['mask'],-1e4);per=-(F.log_softmax(pred,1)*q['truth']).sum(1)/q['truth'].sum(1).clamp_min(1);loss=(per*w).sum()/w.sum().clamp_min(1)+m.penalty();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    return m,float(loss.detach())

def expansion_pools(future,scores,old,eligible,pop):
    rare=eligible&(pop[None]>=1)&(pop[None]<=5);selected=old|top_mask(future,rare&~old&(future>0),100)
    # Auxiliary proposals belong to fitted normalization/projection, not deployed candidate rules.
    _,previous_union=candidate_pools(scores,old,eligible,pop);expanded=previous_union|top_mask(future,rare&~previous_union&(future>0),100);fused=(rr(future,rare)+rr(scores['neighbor'],rare)+rr(scores['graph'],rare))/3;consensus=old|top_mask(fused,rare&~old&((future>0)|(scores['neighbor']>0)|(scores['graph']>0)),100)
    return selected,selected|expanded|consensus

def expansion_features(ctx,scores,future,users,items):
    f,names=features(ctx,scores,users,items);eligible=~ctx.seen&ctx.active[None];pop=ctx.x.sum(0);rare=eligible&(pop[None]>=1)&(pop[None]<=5);extra=np.stack([future[users,items],transform(future,eligible,'zscore')[users,items],rr(future,rare)[users,items]],1)
    return np.column_stack([f,extra]).astype(np.float32),names+['future_raw','future_z','future_tailrrf']

def pack(rows,mean,std,cm,cs):
    groups=np.concatenate([r['groups'] for r in rows]);width=int(groups.max());mask=np.arange(width)[None]<groups[:,None];out={'mask':mask};f=np.concatenate([r['features'] for r in rows]);out['x']=np.zeros((*mask.shape,len(mean)),np.float32);out['x'][mask]=np.clip((f-mean)/std,-5,5)
    for key,dtype in [('old',bool),('truth',np.float32),('teacher',np.float32),('pop',np.float32),('items',np.int64),('pool',bool)]:
        v=np.zeros(mask.shape,dtype=dtype);v[mask]=np.concatenate([r[key] for r in rows]);out[key]=v
    out['users']=np.tile(np.arange(len(rows[0]['groups'])),len(rows));out['context']=np.clip((np.concatenate([r['context'] for r in rows])-cm)/cs,-5,5).astype(np.float32);return {k:torch.from_numpy(v) for k,v in out.items()}

def to_device(q):
    for key in ['train','outer']:
        q[key]={k:v.cuda() for k,v in q[key].items()};q[key]['phi']=phi(q[key]['x']);del q[key]['x']
    q['init']=q['init'].cuda();return q

def infer_student(m,b):
    with torch.no_grad():return torch.where(b['old'],b['teacher'],m(b['phi'],b['users'],b['context'])).masked_fill(~b['pool'],-1e4).cpu().numpy()

def fit_student(q,seed,epochs=150):
    torch.manual_seed(seed);m=Student(q['shape'][0],q['init']);opt=torch.optim.Adam(m.parameters(),lr=.01);b=q['train'];y=b['truth']*b['pool'];valid=y.sum(1)>0;cnt=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,b['users'],valid.float());rng=np.random.default_rng(seed);boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);w=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32)[b['users']]*valid/cnt[b['users']].clamp_min(1)
    for _ in range(epochs):
        student=m(b['phi'],b['users'],b['context']);s=torch.where(b['old'],b['teacher'],student).masked_fill(~b['pool'],-1e4);ce=-(F.log_softmax(s,1)*y).sum(1)/y.sum(1).clamp_min(1);mse=((student-b['teacher']).square()*b['old']).sum(1)/b['old'].sum(1).clamp_min(1);loss=((ce+.1*mse)*w).sum()/w.sum().clamp_min(1)+m.penalty();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    return m,float(loss.detach())

def dense(values,b,shape):
    u,j=np.nonzero(b['pool'].cpu().numpy());out=np.full(shape,-1e6,np.float32);out[u,b['items'].cpu().numpy()[u,j]]=values[u,j];return out
