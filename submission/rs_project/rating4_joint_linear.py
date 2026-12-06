"""BCE-SWA QueryRanker with jointly trained linear skip, fixed three-seed mean."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import rating4_standalone as core
from .rating4_bce import objective
from .data import load_data,sha256
def export(config,out):
    data=load_data('../data');rows=[];scores=[]
    for seed in config['seeds']:
        folder=out/f'seed{seed}';done=json.loads((folder/'complete.json').read_text());assert done['status']=='complete' and done['checkpoint_exact'] and done['fit_interactions']==80621;assert done['data_hashes']==data.hashes;assert done['source_sha256']==sha256(__file__);assert sha256(folder/'model.pt')==done['checkpoint_sha256'];assert sha256(folder/'predictions.npz')==done['prediction_sha256'];scores.append(np.load(folder/'predictions.npz')['scores']);rows.append(done)
    mean=np.mean(scores,axis=0,dtype=np.float64).astype(np.float32);seen=data.matrix(np.arange(len(data.users)),dtype=bool);ranks=core.topk(mean,seen,seen.any(0),20);check=core.write_submission(out/'recommendations.csv',data,ranks,seen);np.savez_compressed(out/'predictions.npz',scores=mean,rankings=ranks)
    result=dict(status='complete',models=rows,data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,local_rating4=config['local_rating4'],final_refit_validation_ndcg20=None,csv_sha256=sha256(out/'recommendations.csv'),csv_check=check,source_sha256=sha256(__file__),prepared_sha256=config['prepared_sha256']);core.dump(out/'complete.json',result);return result


class Model(nn.Module):
 def __init__(self,q,state):
  super().__init__();self.net=core.model(q);self.linear=nn.Parameter(torch.zeros(138,device='cuda'));self.net.load_state_dict(state)
 def components(self,x,mask):
  base=self.net.components(x,mask);linear=(x.clamp(-20,20)*self.linear).sum(-1).masked_fill(~mask,0);return base+linear[...,None]
 def forward(self,x,mask):return self.components(x,mask).mean(-1)
def train(q,seed,state,epochs=12,limit=None):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Model(q,state);opt=torch.optim.AdamW([dict(params=m.net.parameters(),lr=.0001),dict(params=[m.linear],lr=.0001)],weight_decay=.0001);n=len(q['train']) if limit is None else limit;trace=[];average=None;averages=0
 for ep in range(1,epochs+1):
  tick=time.monotonic();m.train();order=rng.permutation(n);total=0.;steps=0
  for j in range(0,n,16):
   ix=torch.as_tensor(order[j:j+16],device='cuda');mask=q['mask'][ix];first=m.components(q['train'][ix],mask);second=m.components(q['train'][ix],mask);loss=objective(first,second,q['ratings'][ix],mask,q['ideal_high'][ix])+.01*m.linear.square().sum();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(loss.detach());steps+=1
  if ep>=7:
   averages+=1
   if average is None:average={k:v.detach().clone() for k,v in m.state_dict().items()}
   else:
    for k,v in m.state_dict().items():average[k].add_((v.detach()-average[k])/averages)
  trace.append(dict(epoch=ep,loss=total/steps,seconds=time.monotonic()-tick));print('EPOCH',seed,trace[-1],flush=True)
 if average is not None:m.load_state_dict(average)
 return m,trace
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--out',required=True);a=ap.parse_args();core.setup();c=json.loads(Path(a.config).read_text());assert c['seeds']==[2020,2021,2022] and a.seed in c['seeds'];assert core.sha256(c['prepared'])==c['prepared_sha256'];q=core.gpu_q(torch.load(c['prepared'],map_location='cpu',weights_only=False));q['ideal_high']=q['ideal_high'].cuda();d=core.load_data('../data');assert q['data_hashes']==d.hashes and q['fit_interactions']==80621 and q['historical_queries']==3660
 base=next(v for v in c['full_base_checkpoints'] if v['seed']==a.seed);assert core.sha256(base['path'])==base['sha256'];ck=torch.load(base['path'],map_location='cpu',weights_only=False);assert ck['data_hashes']==d.hashes and ck['fit_interactions']==80621
 for k in ['mean','std','knots']:np.testing.assert_array_equal(q[k],ck[k])
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False);tick=time.monotonic();m,trace=train(q,a.seed,ck['state_dict']);score=core.predict(m,q);path=out/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,seed=a.seed,trace=trace,mean=q['mean'],std=q['std'],knots=q['knots'],data_hashes=d.hashes,fit_interactions=80621),path);del m;gc.collect();torch.cuda.empty_cache();fresh=Model(q,ck['state_dict']);fresh.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict']);np.testing.assert_array_equal(score,core.predict(fresh,q));np.savez_compressed(out/'predictions.npz',scores=score)
 core.dump(out/'complete.json',dict(status='complete',seed=a.seed,fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,checkpoint_sha256=core.sha256(path),prediction_sha256=core.sha256(out/'predictions.npz'),data_hashes=d.hashes,source_sha256=core.sha256(__file__),config_sha256=core.sha256(a.config),prepared_sha256=c['prepared_sha256'],base_checkpoint=base,seconds=time.monotonic()-tick));print('COMPLETE',a.seed,flush=True)
if __name__=='__main__':main()
