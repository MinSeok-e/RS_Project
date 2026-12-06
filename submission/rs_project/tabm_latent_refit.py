"""Fixed TabM latent candidate-context ranker; seeds 2020-2022, IDCG CE."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import tabm_author as tabm
from . import rating4_standalone as core
from .rating4_idcg_bag import idcg_ce
from .data import load_data,sha256

class Model(nn.Module):
 def __init__(self,s):
  super().__init__();self.s=s;h=s['hidden'];k=s['members'];self.first=tabm.TabM.make(n_num_features=138,d_out=None,n_blocks=1,d_block=h,k=k,dropout=s['dropout']);self.second=tabm.LinearBatchEnsemble(3*h,h,k=k,scaling_init='ones');self.third=tabm.LinearBatchEnsemble(h,h,k=k,scaling_init='ones');self.head=tabm.LinearEnsemble(h,1,k=k);self.drop=nn.Dropout(s['dropout'])
 def forward(self,x,mask):
  h=self.first(x[mask].clamp(-20,20));padded=x.new_zeros((*mask.shape,*h.shape[1:]));padded[mask]=h;mean=padded.sum(1)/mask.sum(1)[:,None,None];maximum=padded.masked_fill(~mask[:,:,None,None],-torch.inf).max(1).values
  h=torch.cat([h,mean[:,None].expand_as(padded)[mask],maximum[:,None].expand_as(padded)[mask]],-1);h=self.drop(F.relu(self.second(h)));h=self.drop(F.relu(self.third(h)));value=self.head(h).squeeze(-1);score=x.new_full((*mask.shape,value.shape[-1]),-1e4);score[mask]=value;return score,None

def setup():
 core.setup();torch.backends.mha.set_fastpath_enabled(False);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
@torch.no_grad()
def predict(m,q,batch=16):
 m.eval();values=[]
 for j in range(0,len(q['outer']),batch):
  mask=q['outer_mask'][j:j+batch];values.append(m(q['outer'][j:j+batch],mask)[0].mean(-1)[mask].cpu().numpy())
 score=np.full(q['shape'],-1e6,np.float32);score[q['outer_users'],q['outer_items']]=np.concatenate(values);assert np.isfinite(score).all();return score

def train(q,s,seed,epochs=None,limit=None):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Model(s).cuda();opt=torch.optim.AdamW(m.parameters(),lr=s['lr'],weight_decay=s['weight_decay']);trace=[];n=len(q['train']) if limit is None else limit
 for ep in range(1,(epochs or s['epochs'])+1):
  tick=time.monotonic();m.train();order=rng.permutation(n);total=0.;steps=0
  for j in range(0,n,s['batch']):
   ix=torch.as_tensor(order[j:j+s['batch']],device='cuda');a=m(q['train'][ix],q['mask'][ix]);value=idcg_ce(a[0],q['ratings'][ix],q['ideal_high'][ix]);assert torch.isfinite(value)
   opt.zero_grad(set_to_none=True);value.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(value.detach());steps+=1
  row=dict(epoch=ep,loss=total/steps,seconds=time.monotonic()-tick);trace.append(row)
  if ep==1 or ep%5==0:print('EPOCH',seed,json.dumps(row),flush=True)
 return m,trace

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();setup();c=json.loads(Path(args.config).read_text());assert c['seeds']==[2020,2021,2022];s=c['spec'];assert s['epochs']==30 and s['objective']=='idcg'
 for path,h in c['source_sha256'].items():assert sha256(path)==h
 assert sha256(c['prepared'])==c['prepared_sha256'];q=core.gpu_q(torch.load(c['prepared'],map_location='cpu',weights_only=False));q['ideal_high']=q['ideal_high'].cuda();d=load_data('../data');assert q['data_hashes']==d.hashes and q['fit_interactions']==80621 and q['historical_queries']==3660
 out=Path(args.out);out.mkdir(exist_ok=False,parents=True);total=np.zeros(d.shape,np.float64);records=[]
 for seed in c['seeds']:
  folder=out/f'seed{seed}';folder.mkdir();m,trace=train(q,s,seed);scores=predict(m,q);path=folder/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,seed=seed,trace=trace,mean=q['mean'],std=q['std'],data_hashes=d.hashes,fit_interactions=80621),path);del m;gc.collect();torch.cuda.empty_cache()
  ck=torch.load(path,map_location='cpu',weights_only=False);np.testing.assert_array_equal(ck['mean'],q['mean']);np.testing.assert_array_equal(ck['std'],q['std']);fresh=Model(s).cuda();fresh.load_state_dict(ck['state_dict']);np.testing.assert_array_equal(scores,predict(fresh,q));total+=scores;np.savez_compressed(folder/'predictions.npz',scores=scores);row=dict(seed=seed,checkpoint_exact=True,normalizer_exact=True,checkpoint_sha256=sha256(path),prediction_sha256=sha256(folder/'predictions.npz'));records.append(row);core.dump(folder/'complete.json',row);del fresh,ck;gc.collect();torch.cuda.empty_cache()
 scores=(total/3).astype(np.float32);seen=d.matrix(np.arange(len(d.users)),dtype=bool);ranks=core.topk(scores,seen,seen.any(0),20);check=core.write_submission(out/'recommendations.csv',d,ranks,seen);np.savez_compressed(out/'predictions.npz',scores=scores,rankings=ranks)
 core.dump(out/'complete.json',dict(status='complete',seeds=records,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,prepared_sha256=c['prepared_sha256'],config_sha256=sha256(args.config),source_sha256=c['source_sha256'],csv_sha256=sha256(out/'recommendations.csv'),csv_check=check,final_refit_validation_ndcg20=None))
if __name__=='__main__':main()
