"""Fixed 75% standardized TabM+BCE and 25% feature-linear IDCG ranker."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import tabm_latent_refit as tab
from .rating4_idcg_bag import objective,idcg_ce
from .rating4_bce import balanced_bce
from .data import load_data,sha256
core=tab.core;setup=tab.setup;Model=tab.Model
class Linear(nn.Module):
 def __init__(self):
  super().__init__();self.global_weight=nn.Parameter(torch.zeros(138))
 def forward(self,x,mask):return (x.clamp(-20,20)*self.global_weight[None,None]).sum(-1).masked_fill(~mask,-1e4)[...,None]
 def penalty(self):return .001*self.global_weight.square().sum()
def train_neural(q,s,seed,epochs=None,limit=None):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Model(s).cuda();opt=torch.optim.AdamW(m.parameters(),lr=s['lr'],weight_decay=s['weight_decay']);n=len(q['train']) if limit is None else limit;trace=[]
 for ep in range(1,(epochs or s['epochs'])+1):
  tick=time.monotonic();m.train();order=rng.permutation(n);total=0.;steps=0
  for j in range(0,n,s['batch']):
   ix=torch.as_tensor(order[j:j+s['batch']],device='cuda');mask=q['mask'][ix];first=m(q['train'][ix],mask)[0];second=m(q['train'][ix],mask)[0];ratings=q['ratings'][ix];ideal=q['ideal_high'][ix];value=objective(first,second,ratings,ideal)+s['coefficient']*.5*(balanced_bce(first,ratings,mask,ideal)+balanced_bce(second,ratings,mask,ideal));assert torch.isfinite(value);opt.zero_grad(set_to_none=True);value.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(value.detach());steps+=1
  trace.append(dict(epoch=ep,loss=total/steps,seconds=time.monotonic()-tick))
  if ep==1 or ep%5==0:print('NEURAL',seed,trace[-1],flush=True)
 return m,trace
def train_linear(q,seed,epochs=80):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Linear().cuda();opt=torch.optim.Adam(m.parameters(),lr=.01)
 for ep in range(epochs):
  for ix in np.array_split(rng.permutation(len(q['train'])),int(np.ceil(len(q['train'])/64))):
   ix=torch.as_tensor(ix,device='cuda');scores=m(q['train'][ix],q['mask'][ix]);loss=idcg_ce(scores,q['ratings'][ix],q['ideal_high'][ix])+m.penalty();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
 return m
@torch.no_grad()
def predict_linear(m,q):
 values=[]
 for j in range(0,len(q['outer']),16):
  mask=q['outer_mask'][j:j+16];values.append(m(q['outer'][j:j+16],mask)[...,0][mask].cpu().numpy())
 scores=np.full(q['shape'],-1e6,np.float32);scores[q['outer_users'],q['outer_items']]=np.concatenate(values);return scores
def combine(neural,linear):
 mask=neural>-1e5;np.testing.assert_array_equal(mask,linear>-1e5);parts=[]
 for scores in [neural,linear]:
  scores=scores.astype(np.float64);out=np.zeros_like(scores)
  for u in range(len(scores)):
   v=scores[u,mask[u]];assert v.std()>1e-8;out[u,mask[u]]=(v-v.mean())/v.std()
  parts.append(out)
 out=np.full(neural.shape,-1e6,np.float32);out[mask]=(.75*parts[0][mask]+.25*parts[1][mask]).astype(np.float32);return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();setup();c=json.loads(Path(args.config).read_text());assert c['seeds']==[2020,2021,2022];s=c['spec'];assert s['epochs']==30 and s['coefficient']==.1
 for f,h in c['source_sha256'].items():assert sha256(f)==h
 assert sha256(c['prepared'])==c['prepared_sha256'];q=core.gpu_q(torch.load(c['prepared'],map_location='cpu',weights_only=False));q['ideal_high']=q['ideal_high'].cuda();d=load_data('../data');assert q['data_hashes']==d.hashes and q['fit_interactions']==80621 and q['historical_queries']==3660;out=Path(args.out);out.mkdir(parents=True,exist_ok=False);total=np.zeros(d.shape,np.float64);rows=[]
 for seed in c['seeds']:
  folder=out/f'seed{seed}';folder.mkdir();m,trace=train_neural(q,s,seed);linear=train_linear(q,seed);ns=tab.predict(m,q);ls=predict_linear(linear,q);scores=combine(ns,ls);path=folder/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},linear_state_dict={k:v.detach().cpu() for k,v in linear.state_dict().items()},config=c,seed=seed,trace=trace,mean=q['mean'],std=q['std'],data_hashes=d.hashes,fit_interactions=80621),path);del m,linear;gc.collect();torch.cuda.empty_cache();ck=torch.load(path,map_location='cpu',weights_only=False);np.testing.assert_array_equal(ck['mean'],q['mean']);np.testing.assert_array_equal(ck['std'],q['std']);m=Model(s).cuda();m.load_state_dict(ck['state_dict']);linear=Linear().cuda();linear.load_state_dict(ck['linear_state_dict']);np.testing.assert_array_equal(ns,tab.predict(m,q));np.testing.assert_array_equal(ls,predict_linear(linear,q));np.testing.assert_array_equal(scores,combine(tab.predict(m,q),predict_linear(linear,q)));np.savez_compressed(folder/'predictions.npz',scores=scores,neural_scores=ns,linear_scores=ls);total+=scores;row=dict(seed=seed,checkpoint_exact=True,normalizer_exact=True,checkpoint_sha256=sha256(path),prediction_sha256=sha256(folder/'predictions.npz'));rows.append(row);core.dump(folder/'complete.json',row);del m,linear,ck;gc.collect();torch.cuda.empty_cache()
 scores=(total/3).astype(np.float32);seen=d.matrix(np.arange(len(d.users)),dtype=bool);ranks=core.topk(scores,seen,seen.any(0),20);check=core.write_submission(out/'recommendations.csv',d,ranks,seen);np.savez_compressed(out/'predictions.npz',scores=scores,rankings=ranks);core.dump(out/'complete.json',dict(status='complete',seeds=rows,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,prepared_sha256=c['prepared_sha256'],config_sha256=sha256(args.config),source_sha256=c['source_sha256'],csv_sha256=sha256(out/'recommendations.csv'),csv_check=check,final_refit_validation_ndcg20=None))
if __name__=='__main__':main()
