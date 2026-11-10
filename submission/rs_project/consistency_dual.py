"""Selected noise-consistent quadratic head and bidirectional ridge recommender."""
import numpy as np
import torch
from .mapped_linear import MappedLinear
from .context_refit import linear_prediction
from .personal_rating_refit import prepare

def fit_consistency(data,flat,full,stats,served,out,reference=None):
 out.mkdir();q=prepare(flat,full);cm=stats.mean(0);cs=stats.std(0).clip(.001)
 cx=torch.as_tensor(np.clip((stats-cm)/cs,-5,5),device='cuda');co=torch.as_tensor(np.clip((served-cm)/cs,-5,5),device='cuda');users=torch.as_tensor(flat['users'],device='cuda');bag=[]
 for seed in [2020,2021,2022,2023]:
  torch.manual_seed(seed);m=MappedLinear(data.shape[0],'quadratic').cuda();opt=torch.optim.Adam(m.parameters(),lr=.01)
  rng=np.random.default_rng(seed);count=np.bincount(rng.integers(0,data.shape[0],data.shape[0]),minlength=data.shape[0]);count=count/count.mean();weight=torch.as_tensor(count[flat['users']],device='cuda',dtype=torch.float32)*(q['truth'].sum(1)>0)
  x=q['train'];mask=q['mask'];truth=q['truth']
  for _ in range(100):
   pred=m(x,mask,users,cx);per=-(torch.log_softmax(pred,dim=1)*truth).sum(1)/truth.sum(1).clamp_min(1);loss=(per*weight).sum()/weight.sum().clamp_min(1)
   pert=m(x+torch.randn_like(x)*.05,mask,users,cx)
   centered=(pred-(pred*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True))-(pert-(pert*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True))
   loss=loss+.1*(centered.square()*mask).sum()/mask.sum()+m.penalty(dict(user_penalty=10.,context_penalty=1.));assert torch.isfinite(loss)
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
  m.eval();s=linear_prediction(m,q,co,data.shape,full)
  state={k:v.detach().cpu() for k,v in m.state_dict().items()}
  ck=dict(state_dict=state,mean=q['mean'],std=q['std'],context_mean=cm,context_std=cs,seed=seed,epochs=100)
  path=out/f'seed{seed}.pt';torch.save(ck,path)
  replay=MappedLinear(data.shape[0],'quadratic').cuda();replay.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict']);replay.eval();np.testing.assert_allclose(linear_prediction(replay,q,co,data.shape,full),s,atol=1e-6,rtol=1e-5)
  if reference:
   old=torch.load(reference/f'seed{seed}.pt',map_location='cpu',weights_only=True)
   for k,v in state.items():np.testing.assert_allclose(v.numpy(),old[k].numpy(),atol=1e-6,rtol=1e-5)
  bag.append(s);print('CONSISTENCY',seed,float(loss.detach()),flush=True)
 return np.mean(bag,axis=0)

@torch.no_grad()
def dual_ridge(x):
 """EASE300 and diagonal-zero user ridge300, equal standardized-score average."""
 reg=300.;m=x@x.T;m.diagonal().add_(reg);a=torch.linalg.solve(m,x);diagonal=(1-(x*a).sum(0))/reg
 item=x-(x-(x@x.T)@a)/reg/diagonal
 p=torch.linalg.inv(m);b=-p/p.diag()[None];b.diagonal().zero_();user=b.T@x
 ok=(x==0)&(x.sum(0)>0)[None]
 def std(v):
  mean=(v*ok).sum(1,keepdim=True)/ok.sum(1,keepdim=True);sd=(((v-mean).square()*ok).sum(1,keepdim=True)/ok.sum(1,keepdim=True)).sqrt().clamp_min(1e-8);return (v-mean)/sd
 return (.5*std(item)+.5*std(user)).cpu().numpy()
