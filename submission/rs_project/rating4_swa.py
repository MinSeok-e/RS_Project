"""Fixed BCE Query Ranker: average epoch21-30 weights, then three seed scores."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from . import rating4_standalone as core
from .rating4_idcg_bag import build
from .data import load_data,sha256
from .rating4_bce import objective as bce_objective


def train(q,seed,epochs=30,limit=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=core.model(q);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);trace=[];average=None;averages=0;n=len(q['train']) if limit is None else limit
    for ep in range(1,epochs+1):
        start=time.monotonic();m.train();order=rng.permutation(n);total=0.;steps=0
        for offset in range(0,n,16):
            ix=torch.as_tensor(order[offset:offset+16],device='cuda');first=m.components(q['train'][ix],q['mask'][ix]);second=m.components(q['train'][ix],q['mask'][ix]);loss=bce_objective(first,second,q['ratings'][ix],q['mask'][ix],q['ideal_high'][ix]);assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(loss.detach());steps+=1
        if ep>=21:
            averages+=1
            if average is None:average={k:v.detach().clone() for k,v in m.state_dict().items()}
            else:
                for k,v in m.state_dict().items():average[k].add_((v.detach()-average[k])/averages)
        trace.append(dict(epoch=ep,loss=total/steps,seconds=time.monotonic()-start))
        if ep%10==0:print('EPOCH',seed,trace[-1],flush=True)
    if average is not None:m.load_state_dict(average)
    return m,trace


def export(config,out):
    data=load_data('../data');rows=[];scores=[]
    for seed in config['seeds']:
        folder=out/f'seed{seed}';done=json.loads((folder/'complete.json').read_text());assert done['status']=='complete' and done['checkpoint_exact'] and done['fit_interactions']==80621;assert done['data_hashes']==data.hashes;assert done['source_sha256']==sha256(__file__);assert sha256(folder/'model.pt')==done['checkpoint_sha256'];assert sha256(folder/'predictions.npz')==done['prediction_sha256'];scores.append(np.load(folder/'predictions.npz')['scores']);rows.append(done)
    mean=np.mean(scores,axis=0,dtype=np.float64).astype(np.float32);seen=data.matrix(np.arange(len(data.users)),dtype=bool);ranks=core.topk(mean,seen,seen.any(0),20);check=core.write_submission(out/'recommendations.csv',data,ranks,seen);np.savez_compressed(out/'predictions.npz',scores=mean,rankings=ranks)
    result=dict(status='complete',models=rows,data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,local_rating4=config['local_rating4'],final_refit_validation_ndcg20=None,csv_sha256=sha256(out/'recommendations.csv'),csv_check=check,source_sha256=sha256(__file__),prepared_sha256=config['prepared_sha256']);core.dump(out/'complete.json',result);return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--prepared',required=True);ap.add_argument('--prepare',action='store_true');ap.add_argument('--combine',action='store_true');ap.add_argument('--seed',type=int);ap.add_argument('--out');a=ap.parse_args();c=json.loads(Path(a.config).read_text())
    if a.combine:export(c,Path(a.out));return
    core.setup()
    if a.prepare:
        _,q=build(c,True);torch.save(core.cpu_q(q),a.prepared);print('PREPARED',q['historical_queries'],q['fit_interactions']);return
    assert a.seed in c['seeds'] and c['seeds']==[2020,2021,2022] and c['epochs']==30 and c['swa_start']==21;assert sha256(a.prepared)==c['prepared_sha256'];q=core.gpu_q(torch.load(a.prepared,map_location='cpu',weights_only=False));q['ideal_high']=q['ideal_high'].cuda();data=load_data('../data');assert q['data_hashes']==data.hashes and q['fit_interactions']==80621 and q['historical_queries']==3660
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();m,trace=train(q,a.seed,c['epochs']);scores=core.predict(m,q);checkpoint=out/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,seed=a.seed,trace=trace,mean=q['mean'],std=q['std'],knots=q['knots'],data_hashes=data.hashes,fit_interactions=80621),checkpoint)
    del m;gc.collect();torch.cuda.empty_cache();fresh=core.model(q);fresh.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']);np.testing.assert_array_equal(scores,core.predict(fresh,q));np.savez_compressed(out/'predictions.npz',scores=scores)
    result=dict(status='complete',seed=a.seed,epochs=c['epochs'],fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,checkpoint_sha256=sha256(checkpoint),prediction_sha256=sha256(out/'predictions.npz'),data_hashes=data.hashes,source_sha256=sha256(__file__),config_sha256=sha256(a.config),prepared_sha256=c['prepared_sha256'],seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name());core.dump(out/'complete.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
