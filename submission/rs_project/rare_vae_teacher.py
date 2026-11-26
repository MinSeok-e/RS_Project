"""Five fixed-budget large two-history VAE teachers for rare-item features."""
import gc, hashlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .linear_future import independent_positive_loss
from .filter_sequence import sample_prefixes

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def matrix(h,n):
    x=np.zeros((len(h),n),np.float32)
    for u,a in enumerate(h):x[u,a]=1
    return x
def full_scores(raw,active,shape):
    s=np.zeros(shape,np.float32);s[:,active]=raw;return s

class Net(nn.Module):
    def __init__(self,ni,nu,p,kind):
        super().__init__();self.kind=kind;self.p=p;self.multi=True;self.vae=True;assert kind=='large_multiscale_vae';d=p['latent'];h=p['hidden']
        self.e1=nn.Linear(ni*(2 if self.multi else 1),h);self.e2=nn.Linear(h,d*(2 if self.vae else 1));self.d1=nn.Linear(d,h);self.d2=nn.Linear(h,ni)
        for m in [self.e1,self.e2,self.d1,self.d2]:nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,long,recent,users,epsilon=None):
        z=F.normalize(long,dim=1)
        if self.multi:z=torch.cat([z,F.normalize(recent,dim=1)],1)
        z=F.dropout(z,self.p['dropout'],self.training);z=self.e2(torch.tanh(self.e1(z)));kl=z.new_zeros(())
        if self.vae:
            mu,lv=z.chunk(2,1);kl=.5*(mu.square()+lv.exp()-lv-1).mean();z=mu
            if self.training:z=mu+(.5*lv).exp()*(torch.randn_like(mu) if epsilon is None else epsilon)
        return self.d2(torch.tanh(self.d1(z))),kl

def prepare(h,n):
    x=matrix(h,n);active=np.flatnonzero(x.any(0));mapping=np.full(n,-1,int);mapping[active]=np.arange(len(active));pos=np.full((len(h),len(active)),-1,np.int32)
    for u,v in enumerate(h):pos[u,mapping[v]]=np.arange(len(v))
    return x,active,torch.tensor(pos,device='cuda'),np.array(list(map(len,h)))

def batch(pos,users,ends,p,kind):
    v=pos[users];seen=(v>=0)&(v<ends[:,None]);long=seen.float();age=ends[:,None]-1-v;recent=torch.exp2(-age.clamp_min(0).float()/p['recent_half_life'])*long
    horizon=torch.ceil(ends*.25).long().clamp(1,100);truth=(v>=ends[:,None])&(v<ends[:,None]+horizon[:,None]);allowed=~seen
    assert truth.any(1).all() and allowed[truth].all()
    return long,recent,truth,allowed

@torch.no_grad()
def scores(m,pos,length,p):
    m.eval();out=[]
    for begin in range(0,len(pos),p['batch']):
        users=torch.arange(begin,min(begin+p['batch'],len(pos)),device='cuda');end=torch.tensor(length[begin:begin+p['batch']],device='cuda');v=pos[users];long=(v>=0).float();recent=torch.exp2(-(end[:,None]-1-v).clamp_min(0).float()/p['recent_half_life'])*long;out.append(m(long,recent,users)[0])
    return torch.cat(out).cpu().numpy()

def train(h,n,p,kind,seed,epochs,checkpoints=(),target=None):
    start=time.monotonic();x,active,pos,length=prepare(h,n);torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Net(len(active),len(h),p,kind).cuda();opt=torch.optim.Adam(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay']);trace=[];losses=[];saved={}
    for ep in range(1,epochs+1):
        m.train();users,ends=sample_prefixes(length,p['prefix'],rng)
        values=[]
        for begin in range(0,len(users),p['batch']):
            u=torch.tensor(users[begin:begin+p['batch']],device='cuda');end=torch.tensor(ends[begin:begin+p['batch']],device='cuda');xx,recent,truth,allowed=batch(pos,u,end,p,kind);s,kl=m(xx,recent,u);loss=independent_positive_loss(s,truth,allowed)+p['kl_weight']*min(1.,ep/p['kl_warmup_epochs'])*kl
            assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();values.append(float(loss.detach()))
        losses.append(float(np.mean(values)))

    s=full_scores(scores(m,pos,length,p),active,x.shape);ck=dict(state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()},kind=kind,protocol=p,active=active.tolist(),fit_hash=digest(x),seed=seed,epochs=epochs,trace=trace,losses=losses,seconds=time.monotonic()-start);del m,opt,pos;gc.collect();torch.cuda.empty_cache();return s,ck,saved

def restore(ck,h,n):
    x,active,pos,length=prepare(h,n);assert ck['fit_hash']==digest(x);np.testing.assert_array_equal(active,ck['active']);m=Net(len(active),len(h),ck['protocol'],ck['kind']).cuda();m.load_state_dict(ck['state']);s=full_scores(scores(m,pos,length,ck['protocol']),active,x.shape);del m,pos;gc.collect();torch.cuda.empty_cache();return s

def mathcheck(p):
    torch.manual_seed(307);m=Net(7,3,{**p,'hidden':5,'latent':2,'dropout':0.},'large_multiscale_vae').double().cuda();a=torch.rand(3,7,device='cuda',dtype=torch.float64);b=torch.rand_like(a);users=torch.arange(3,device='cuda');eps=torch.randn(3,2,device='cuda',dtype=torch.float64);got,kl=m(a,b,users,eps)
    an=a.cpu().numpy();bn=b.cpu().numpy();z=np.concatenate([an/np.linalg.norm(an,axis=1,keepdims=True),bn/np.linalg.norm(bn,axis=1,keepdims=True)],1)
    def linear(z,l):return z@l.weight.detach().cpu().numpy().T+l.bias.detach().cpu().numpy()
    mu,lv=np.split(linear(np.tanh(linear(z,m.e1)),m.e2),2,1);want=linear(np.tanh(linear(mu+np.exp(.5*lv)*eps.cpu().numpy(),m.d1)),m.d2);np.testing.assert_allclose(got.detach().cpu(),want,atol=1e-12,rtol=1e-12);np.testing.assert_allclose(float(kl.detach()),.5*(mu**2+np.exp(lv)-lv-1).mean(),atol=1e-12,rtol=1e-12)
    h=[np.array([2,0,4,1,3]),np.array([1,3,0,2])];x,active,pos,length=prepare(h,5);u=torch.tensor([0,1],device='cuda');end=torch.tensor([3,2],device='cuda');xx,rr,truth,allow=batch(pos,u,end,p,'large_multiscale_vae');np.testing.assert_array_equal(truth.cpu(),np.array([[0,1,0,0,0],[1,0,0,0,0]],bool));assert not (truth&xx.bool()).any();return dict(numpy_multiscale_vae_and_kl=True,future_targets_and_exclusion=True)
