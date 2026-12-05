"""Fixed high-rating IDCG-weighted R-Drop Query Ranker, three-seed score average.

Uses the published historical CF/linear features. Only original competition
ratings are targets; the full refit adds the former holdout as historical labels.
"""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from . import rating4_standalone as core
from .rerank import context,inner_context
from .data import load_data,sha256


def build(config,full):
    data,q=core.build(config,full);meta=json.loads((Path(config['historical_features'])/'features.json').read_text());counts=[]
    for entry in meta['checks']:
        outer=entry['fold']=='outer'
        if outer and not full:continue
        ctx=context(data,data.train_rows,data.valid_rows) if outer else inner_context(data,entry['fraction'])
        assert not np.intersect1d(ctx.data.train_rows,ctx.data.valid_rows).size
        if not full:assert not np.intersect1d(ctx.data.valid_rows,data.valid_rows).size
        for u,h in enumerate(ctx.histories):
            future=ctx.data.valid_rows[data.users[ctx.data.valid_rows]==u]
            if not outer and 'future_policy' in meta:future=future[:int(np.ceil(len(h)*.25))]
            counts.append(int((data.ratings[future]>=4).sum()))
    counts=np.asarray(counts);assert len(counts)==q['historical_queries'];assert np.all(counts>=(q['ratings'].cpu().numpy()>=4).sum(1))
    q['high_counts']=counts;q['ideal_high']=torch.as_tensor(np.r_[0,np.cumsum(1/np.log2(np.arange(2,22)))][np.minimum(counts,20)],dtype=torch.float32,device='cuda');return data,q


def idcg_ce(scores,ratings,ideal):
    hi=(ratings>=4).to(ratings.dtype);valid=hi.sum(1)>0
    if not valid.any():return scores.sum()*0
    lp=scores.log_softmax(1);mass=hi.sum(1).clamp_min(1);hn=hi/mass[:,None];weight=mass/ideal.clamp_min(1);terms=-(lp*hn[...,None]).sum(1).mean(-1)
    return (terms[valid]*weight[valid]).sum()/weight[valid].sum()


def objective(first,second,ratings,ideal):
    hi=(ratings>=4).to(ratings.dtype);valid=hi.sum(1)>0
    if not valid.any():return first.sum()*0
    base=idcg_ce(first,ratings,ideal);mass=hi.sum(1).clamp_min(1);weight=mass/ideal.clamp_min(1);other=idcg_ce(second,ratings,ideal)
    lp=first.log_softmax(1);lq=second.log_softmax(1);kl=.5*((lp.exp()-lq.exp())*(lp-lq)).sum(1).mean(-1)
    return .5*(base+other)+.1*((kl[valid]*weight[valid]).sum()/weight[valid].sum())


def train(q,seed,epochs=30,limit=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=core.model(q);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);trace=[];n=len(q['train']) if limit is None else limit
    for ep in range(1,epochs+1):
        start=time.monotonic();m.train();order=rng.permutation(n);total=0.;steps=0
        for offset in range(0,n,16):
            ix=torch.as_tensor(order[offset:offset+16],device='cuda');first=m.components(q['train'][ix],q['mask'][ix]);second=m.components(q['train'][ix],q['mask'][ix]);loss=objective(first,second,q['ratings'][ix],q['ideal_high'][ix]);assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(loss.detach());steps+=1
        trace.append(dict(epoch=ep,loss=total/steps,seconds=time.monotonic()-start))
        if ep%10==0:print('EPOCH',seed,trace[-1],flush=True)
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
    assert a.seed in c['seeds'] and c['seeds']==[2020,2021,2022] and c['epochs']==30;assert sha256(a.prepared)==c['prepared_sha256'];q=core.gpu_q(torch.load(a.prepared,map_location='cpu',weights_only=False));q['ideal_high']=q['ideal_high'].cuda();data=load_data('../data');assert q['data_hashes']==data.hashes and q['fit_interactions']==80621 and q['historical_queries']==3660
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();m,trace=train(q,a.seed,c['epochs']);scores=core.predict(m,q);checkpoint=out/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,seed=a.seed,trace=trace,mean=q['mean'],std=q['std'],knots=q['knots'],data_hashes=data.hashes,fit_interactions=80621),checkpoint)
    del m;gc.collect();torch.cuda.empty_cache();fresh=core.model(q);fresh.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']);np.testing.assert_array_equal(scores,core.predict(fresh,q));np.savez_compressed(out/'predictions.npz',scores=scores)
    result=dict(status='complete',seed=a.seed,epochs=c['epochs'],fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,checkpoint_sha256=sha256(checkpoint),prediction_sha256=sha256(out/'predictions.npz'),data_hashes=data.hashes,source_sha256=sha256(__file__),config_sha256=sha256(a.config),prepared_sha256=c['prepared_sha256'],seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name());core.dump(out/'complete.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
