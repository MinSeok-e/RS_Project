"""Fixed IDCG/R-Drop Query Ranker with balanced high-rating BCE auxiliary loss."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from . import rating4_standalone as core
from . import rating4_idcg_bag as base

def reduction(terms,ratings,ideal):
    mass=(ratings>=4).sum(1);ok=mass>0;weight=mass/ideal.clamp_min(1)
    return (terms[ok]*weight[ok]).sum()/weight[ok].sum() if ok.any() else terms.sum()*0

def balanced_bce(scores,ratings,mask,ideal):
    hi=ratings>=4;neg=mask&~hi;pos=(F.softplus(-scores)*hi[...,None]).sum(1).mean(-1)/hi.sum(1).clamp_min(1);negative=(F.softplus(scores)*neg[...,None]).sum(1).mean(-1)/neg.sum(1).clamp_min(1);return reduction(.5*(pos+negative),ratings,ideal)

def objective(first,second,ratings,mask,ideal):
    loss=base.objective(first,second,ratings,ideal)
    return loss+.25*.5*(balanced_bce(first,ratings,mask,ideal)+balanced_bce(second,ratings,mask,ideal))

def train(q,seed,epochs=30,limit=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=core.model(q);op=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);n=len(q['train']) if limit is None else limit;trace=[]
    for ep in range(1,epochs+1):
        start=time.monotonic();m.train();order=rng.permutation(n);total=0.;steps=0
        for offset in range(0,n,16):
            ix=torch.as_tensor(order[offset:offset+16],device='cuda');mask=q['mask'][ix];first=m.components(q['train'][ix],mask);second=m.components(q['train'][ix],mask);loss=objective(first,second,q['ratings'][ix],mask,q['ideal_high'][ix]);assert torch.isfinite(loss);op.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);op.step();total+=float(loss.detach());steps+=1
        trace.append(dict(epoch=ep,loss=total/steps,lr=op.param_groups[0]['lr'],seconds=time.monotonic()-start))
        if ep%10==0:print('EPOCH',seed,trace[-1],flush=True)
    return m,trace

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--prepared',required=True);ap.add_argument('--prepare',action='store_true');ap.add_argument('--out');a=ap.parse_args();core.setup();c=json.loads(Path(a.config).read_text());assert c['seed']==2020 and c['epochs']==30 and c['bce_coefficient']==.25
    if a.prepare:
        _,q=base.build(c,True);torch.save(core.cpu_q(q),a.prepared);return
    start=time.monotonic();assert core.sha256(a.prepared)==c['prepared_sha256'];q=core.gpu_q(torch.load(a.prepared,map_location='cpu',weights_only=False));q['ideal_high']=q['ideal_high'].cuda();d=core.load_data('../data');assert q['fit_interactions']==80621 and q['historical_queries']==3660 and q['data_hashes']==d.hashes and q['train'].shape[-1]==138;out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    m,trace=train(q,c['seed'],c['epochs']);scores=core.predict(m,q);ck=out/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,mean=q['mean'],std=q['std'],knots=q['knots'],trace=trace,data_hashes=d.hashes,fit_interactions=80621),ck);del m;gc.collect();torch.cuda.empty_cache();fresh=core.model(q);fresh.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);np.testing.assert_array_equal(scores,core.predict(fresh,q));ranks=core.topk(scores,q['seen'],q['seen'].any(0),20);check=core.write_submission(out/'recommendations.csv',d,ranks,q['seen']);np.savez_compressed(out/'predictions.npz',scores=scores,rankings=ranks)
    result=dict(status='complete',seed=c['seed'],epochs=c['epochs'],bce_coefficient=.25,fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,checkpoint_sha256=core.sha256(ck),prediction_sha256=core.sha256(out/'predictions.npz'),csv_sha256=core.sha256(out/'recommendations.csv'),csv_check=check,data_hashes=d.hashes,source_sha256=core.sha256(__file__),trainer_sha256=core.sha256(base.__file__),config_sha256=core.sha256(a.config),prepared_sha256=c['prepared_sha256'],selected_local_rating4=c['local_rating4'],final_refit_validation_ndcg20=None,seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name());core.dump(out/'complete.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
