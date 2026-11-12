"""Submitted EASE rare-candidate extension of the user-balanced ensemble.

Auxiliary neighbor/graph proposals define the fitted feature normalization pool;
only EASE proposals are appended to the deployed ranking pool. Existing scores
stay fixed, while a distilled quadratic branch scores the appended movies.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .ensemble import transform

def ridge(x,weights=None,reg=300.):
    z=x if weights is None else x*weights.sqrt()[:,None]
    k=z@z.T+reg*torch.eye(len(x),device=x.device,dtype=x.dtype)
    a=torch.linalg.solve(k,z);diag=(1-(z*a).sum(0))/reg
    score=x-(x-(x@z.T)@a)/reg/diag
    return score,dict(z=z.cpu(),a=a.cpu(),diag=diag.cpu(),reg=reg)


def rr(score,eligible):
    s=np.where(eligible,score,-np.inf);order=np.argsort(-s,1,kind='stable');rank=np.empty(order.shape,np.int32);np.put_along_axis(rank,order,np.broadcast_to(np.arange(s.shape[1]),s.shape),1)
    return (61/(60+rank.astype(np.float32)))*eligible

def top_mask(score,allowed,k):
    out=np.zeros(score.shape,bool)
    for u in range(len(score)):
        ids=np.flatnonzero(allowed[u]);ix=np.lexsort((ids,-score[u,ids]));out[u,ids[ix[:k]]]=True
    return out

def signals(x,recent):
    e,state=ridge(x);n=len(x);pop=x.sum(0).clamp_min(1);length=x.sum(1).clamp_min(1)
    # Exact EASE query product for a different recent-history query.
    a=torch.linalg.solve(x@x.T+300*torch.eye(n,device=x.device,dtype=x.dtype),x);diag=(1-(x*a).sum(0))/300
    er=recent-(recent-(recent@x.T)@a)/300/diag
    z=x*torch.log1p(n/pop).sqrt();z=z/z.norm(dim=1,keepdim=True).clamp_min(1e-12);co=x@x.T;sim=(z@z.T)*co/(co+10);sim.diagonal().zero_();ix=torch.argsort(sim,dim=1,descending=True,stable=True)[:,:min(40,n-1)];keep=torch.zeros_like(sim).scatter_(1,ix,1);sim=sim*keep
    un=(sim@x)/sim.sum(1,keepdim=True).clamp_min(1e-12)
    pui=x/length[:,None];piu=x.T/pop[:,None];graph=((pui@piu)@pui)/pop.pow(.6)[None]
    return {k:v.cpu().numpy() for k,v in dict(ease=e,recent=er,neighbor=un,graph=graph).items()}

def candidate_pools(scores,old,eligible,pop):
    tail=eligible&(pop[None]>=1)&(pop[None]<=5);allowed=tail&~old
    proposals=[top_mask(scores[k],allowed&(scores[k]>0),100) for k in ['ease','neighbor','graph']]
    fused=sum(rr(scores[k],tail) for k in ['ease','neighbor','graph'])/3
    support=(scores['ease']>0)|(scores['neighbor']>0)|(scores['graph']>0)
    proposals.append(top_mask(fused,allowed&support,100))
    selected=old|proposals[0]
    normalization_pool=old|np.logical_or.reduce(proposals)
    return selected,normalization_pool

def features(ctx,scores,users,items):
    x=ctx.x;pop=x.sum(0);length=x.sum(1);elig=~ctx.seen&ctx.active[None];rare=elig&(pop[None]>=1)&(pop[None]<=5);cols=[];names=[]
    for name,s in scores.items():
        views=[s,transform(s,elig,'zscore'),rr(s,elig),rr(s,rare)]
        for label,v in zip(['raw','z','rrf','tailrrf'],views):cols.append(v[users,items]);names.append(name+'_'+label)
    rating=np.zeros_like(x);position=np.zeros_like(x)
    for u,h in enumerate(ctx.histories):
        rows=ctx.data.train_rows[ctx.data.users[ctx.data.train_rows]==u];rating[u,h]=ctx.data.ratings[rows];position[u,h]=np.arange(len(h))/max(len(h)-1,1)
    globalrating=rating.sum()/x.sum();mean=(rating.sum(0)+5*globalrating)/(pop+5);var=(rating**2).sum(0)/pop.clip(1)-(rating.sum(0)/pop.clip(1))**2
    stats=dict(log_pop=np.log1p(pop)[items],support_confidence=(pop/(pop+5))[items],log_history=np.log1p(length)[users],user_rare_fraction=((x*((pop>=1)&(pop<=5))[None]).sum(1)/length)[users],item_rating_shrunk=mean[items],item_rating_std=np.sqrt(var.clip(0))[items],user_rating_mean=(rating.sum(1)/length)[users],item_mean_position=(position.sum(0)/pop.clip(1))[items],item_recent_fraction=((position>.8).sum(0)/pop.clip(1))[items],user_rating_std=np.sqrt(((rating**2).sum(1)/length-(rating.sum(1)/length)**2).clip(0))[users])
    cols.extend(stats.values());names.extend(stats);f=np.stack(cols,1).astype(np.float32);assert np.isfinite(f).all() and f.shape[1]==26
    return f,names

def pack_rows(rows,mean,std,context_mean,context_std):
    groups=np.concatenate([r['groups'] for r in rows]);n=len(groups);width=int(groups.max());out={};mask=np.arange(width)[None]<groups[:,None];out['mask']=mask;out['x']=np.zeros((n,width,26),np.float32)
    raw=np.concatenate([r['features'] for r in rows]);out['x'][mask]=np.clip((raw-mean)/std,-5,5)
    for key,dtype in [('old',bool),('truth',np.float32),('teacher',np.float32),('pop',np.float32),('items',np.int64),('pool',bool)]:
        a=np.zeros((n,width),dtype=dtype);a[mask]=np.concatenate([r[key] for r in rows]);out[key]=a
    out['users']=np.tile(np.arange(len(rows[0]['groups'])),len(rows));out['context']=np.clip((np.concatenate([r['context'] for r in rows])-context_mean)/context_std,-5,5).astype(np.float32)
    return {k:torch.from_numpy(v) for k,v in out.items()}

def phi(x):return torch.cat([torch.ones_like(x[:,:,:1]),x,x.square().clamp_max(16)/4],-1)

class Student(nn.Module):
    def __init__(self,nu,initial):
        super().__init__();d=len(initial);self.register_buffer('initial',initial.clone());self.global_weight=nn.Parameter(initial.clone());self.user_weight=nn.Parameter(torch.zeros(nu,d,device=initial.device));self.context_weight=nn.Parameter(torch.zeros(14,d,device=initial.device))
    def forward(self,x,users,context):return torch.einsum('qnd,qd->qn',x,self.global_weight[None]+self.user_weight[users]+context@self.context_weight)
    def penalty(self):return .001*(self.global_weight-self.initial).square().sum()+10*self.user_weight.square().sum(1).mean()+self.context_weight.square().sum()

def combine(student,batch):
    return torch.where(batch['old'],batch['teacher'],student).masked_fill(~batch['pool'],-1e4)


def to_device(q):
    for name in ['train','outer']:
        q[name]={k:v.cuda() for k,v in q[name].items()};q[name]['phi']=phi(q[name]['x']);del q[name]['x']
    q['init']=q['init'].cuda();return q


def infer(model,batch):
    model.eval()
    with torch.no_grad():return combine(model(batch['phi'],batch['users'],batch['context']),batch).cpu().numpy()


def fit(q,seed,epochs=150):
    torch.manual_seed(seed);m=Student(q['shape'][0],q['init']);opt=torch.optim.Adam(m.parameters(),lr=.01);b=q['train'];mask=b['pool'];truth=b['truth']*mask;valid=truth.sum(1)>0
    rng=np.random.default_rng(seed);cnt=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0]);cnt=cnt/cnt.mean();vc=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,b['users'],valid.float());weight=torch.tensor(cnt,dtype=torch.float32,device='cuda')[b['users']]*valid/vc[b['users']].clamp_min(1)
    for _ in range(epochs):
        student=m(b['phi'],b['users'],b['context']);score=combine(student,b);ce=-(F.log_softmax(score,1)*truth).sum(1)/truth.sum(1).clamp_min(1)
        mse=((student-b['teacher']).square()*b['old']).sum(1)/b['old'].sum(1).clamp_min(1)
        loss=((ce+.1*mse)*weight).sum()/weight.sum().clamp_min(1)+m.penalty();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    return infer(m,q['outer']),{k:v.detach().cpu() for k,v in m.state_dict().items()},float(loss.detach())


def dense(packed,batch,shape):
    mask=batch['pool'].cpu().numpy();u,j=np.nonzero(mask);items=batch['items'].cpu().numpy();out=np.full(shape,-1e6,np.float32);out[u,items[u,j]]=packed[u,j];return out
