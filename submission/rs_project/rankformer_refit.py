"""Fixed three-seed RankFormer refit with binary rating>=4 historical targets.

Author model/loss: maartenbuyl/rankformer@f2722352575079ec37b18e9a1f2fac170cda585e.
Only the loss import is made package-relative; the binary list-head axis is
restored at the call site. See submission/licenses/RankFormer_LICENSE.txt.
"""
import argparse,gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer
from .rankformer_author_model import RankFormer
from .personal_rating_refit import historical,arrays
from .data import load_data,sha256
from .evaluation import topk,write_submission


def dump(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def setup():
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
def make(c):return RankFormer(input_dim=138,max_target=1,list_pred_strength=c['strength'],**c['architecture']).cuda()
def pack(z):
    starts=np.r_[0,np.cumsum(z['groups'])]
    return [np.arange(starts[j],starts[j+1]) for j in range(len(z['groups']))]
def batch(rec,ids):
    ix=np.concatenate([rec[j] for j in ids]);length=torch.tensor([len(rec[j]) for j in ids],device='cuda')
    return torch.as_tensor(ix,device='cuda'),length
@torch.no_grad()
def predict(m,x,rec):
    m.eval();out=np.empty(len(x),np.float32)
    for j in range(0,len(rec),8):
        ix,ln=batch(rec,range(j,min(j+8,len(rec))));score=m(x[ix],ln);out[ix.cpu().numpy()]=score[0].cpu().numpy()
    assert np.isfinite(out).all();return out
def transform(z,pp):return torch.as_tensor(pp.transform(z['x']).astype(np.float32),device='cuda')
def preprocessing(z):return QuantileTransformer(n_quantiles=1000,output_distribution='normal',subsample=100000,random_state=2020).fit(z['x'])
def build(c,full):
    d=load_data('../data');flat=historical(d,Path(c['historical_features']),include_last=full)
    z=dict(x=flat['features'].astype(np.float32),y=(flat['ratings']>=4).astype(np.int32),groups=flat['groups'])
    path=Path(c['full_feature_directory'])/'full_features.npz' if full else Path(c['historical_features'])/'outer.npz'
    if full:
        done=json.loads((path.parent/'complete.json').read_text());assert done['data_hashes']==d.hashes and done['fit_interactions']==len(d.users);assert sha256(path)==done['details']['full_feature_sha256']
    outer=arrays(path);assert 'labels' not in outer;outer=dict(x=outer['features'].astype(np.float32),groups=outer['groups'],users=outer['users'],items=outer['items'])
    seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool);assert not seen[outer['users'],outer['items']].any()
    assert z['x'].shape[1]==outer['x'].shape[1]==138
    return d,z,outer,dict(data_hashes=d.hashes,fit_interactions=len(d.users) if full else len(d.train_rows),historical_queries=len(z['groups']),feature_sources={r['path']:r['sha256'] for r in flat['checks']},query_path=str(path),query_sha256=sha256(path))
def train(x,z,c,seed,epochs=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=make(c);rec=pack(z);y=torch.as_tensor(z['y'],device='cuda',dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=c['optimizer']['lr'],weight_decay=c['optimizer']['weight_decay']);trace=[]
    for ep in range(1,(epochs or c['epochs'])+1):
        tick=time.monotonic();m.train();order=rng.permutation(len(rec));total=0.
        for j in range(0,len(order),8):
            selected=order[j:j+8];ix,ln=batch(rec,selected);out=m(x[ix],ln);loss=m.compute_loss((out[0],out[1].reshape(-1,1)),y[ix],ln);assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=float(loss.detach())*len(selected)
        row=dict(epoch=ep,loss=total/len(rec),seconds=time.monotonic()-tick);trace.append(row);print('EPOCH',seed,json.dumps(row),flush=True)
    return m,trace

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();setup();c=json.loads(Path(a.config).read_text());assert c['seeds']==[2020,2021,2022] and c['epochs']==16 and c['strength']==.1
    assert sha256(c['prepared'])==c['prepared_sha256'];q=torch.load(c['prepared'],map_location='cpu',weights_only=False);d=load_data('../data');assert q['metadata']['data_hashes']==d.hashes and q['metadata']['fit_interactions']==80621 and q['metadata']['historical_queries']==3660
    for path,h in c['source_sha256'].items():assert sha256(path)==h
    z=q['train'];outer=q['outer'];pp=q['normalizer'];x=torch.as_tensor(q['x'],device='cuda');ox=torch.as_tensor(q['ox'],device='cuda');rec=pack(outer);root=Path(a.out);root.mkdir(parents=True,exist_ok=False);total=np.zeros(d.shape,np.float64);records=[]
    for seed in c['seeds']:
        tick=time.monotonic();out=root/f'seed{seed}';out.mkdir();m,trace=train(x,z,c,seed);expected=predict(m,ox,rec);path=out/'model.pt'
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,seed=seed,normalizer=pp,trace=trace,data_hashes=d.hashes,fit_interactions=80621),path);del m;gc.collect();torch.cuda.empty_cache()
        ck=torch.load(path,map_location='cpu',weights_only=False);fresh=make(c);fresh.load_state_dict(ck['state_dict']);replayed=transform(outer,ck['normalizer']);torch.testing.assert_close(replayed,ox,atol=0,rtol=0);np.testing.assert_array_equal(expected,predict(fresh,replayed,rec))
        scores=np.full(d.shape,-1e6,np.float32);scores[outer['users'],outer['items']]=expected;total+=scores;np.savez_compressed(out/'predictions.npz',scores=scores)
        row=dict(seed=seed,checkpoint_exact=True,normalizer_exact=True,checkpoint_sha256=sha256(path),prediction_sha256=sha256(out/'predictions.npz'),seconds=time.monotonic()-tick);dump(out/'complete.json',row);records.append(row);print('FIT',json.dumps(row),flush=True);del fresh,ck,replayed;gc.collect();torch.cuda.empty_cache()
    scores=(total/3).astype(np.float32);seen=d.matrix(np.arange(len(d.users)),dtype=bool);ranks=topk(scores,seen,seen.any(0),20);check=write_submission(root/'recommendations.csv',d,ranks,seen);np.savez_compressed(root/'predictions.npz',scores=scores,rankings=ranks)
    result=dict(status='complete',seeds=records,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,local_rating4=c['local_rating4'],final_refit_validation_ndcg20=None,csv_sha256=sha256(root/'recommendations.csv'),csv_check=check,source_sha256=c['source_sha256'],config_sha256=sha256(a.config),prepared_sha256=c['prepared_sha256'],peak_gpu_bytes=torch.cuda.max_memory_allocated());dump(root/'complete.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
