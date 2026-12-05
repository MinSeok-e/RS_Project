"""IDCG+RDrop Query Ranker with twelve constant-zero input dimensions.

This preserves the selected dimensionality/initialization control, not new rating
features. Fixed seed2020 and30epochs; original138 CF/linear feature inputs.
"""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from . import rating4_standalone as core
from . import rating4_idcg_bag as base

def extend(q):
    assert core.ARCH['embedding']=='raw' and q['train'].shape[-1]==138
    for key in ['train','outer']:
        x=q[key];q[key]=torch.cat([x,torch.zeros((*x.shape[:-1],12),dtype=x.dtype,device=x.device)],-1)
    q['mean']=np.r_[q['mean'],np.zeros(12,np.float32)];q['std']=np.r_[q['std'],np.ones(12,np.float32)];q['knots']=np.concatenate([q['knots'],np.zeros((12,q['knots'].shape[1]),np.float32)])
    return q

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--prepared',required=True);ap.add_argument('--prepare',action='store_true');ap.add_argument('--out');a=ap.parse_args();core.setup();c=json.loads(Path(a.config).read_text());assert c['seed']==2020 and c['epochs']==30 and c['zero_dimensions']==12
    if a.prepare:
        _,q=base.build(c,True);torch.save(core.cpu_q(q),a.prepared);print('PREPARED',q['fit_interactions'],q['historical_queries'],flush=True);return
    start=time.monotonic();assert core.sha256(a.prepared)==c['prepared_sha256'];q=torch.load(a.prepared,map_location='cpu',weights_only=False);d=core.load_data('../data');assert q['fit_interactions']==80621 and q['historical_queries']==3660 and q['data_hashes']==d.hashes;q=core.gpu_q(extend(q));q['ideal_high']=q['ideal_high'].cuda();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    m,trace=base.train(q,c['seed'],c['epochs']);scores=core.predict(m,q);ck=out/'model.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=c,mean=q['mean'],std=q['std'],knots=q['knots'],trace=trace,data_hashes=d.hashes,fit_interactions=80621),ck);del m;gc.collect();torch.cuda.empty_cache();fresh=core.model(q);fresh.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);np.testing.assert_array_equal(scores,core.predict(fresh,q));ranks=core.topk(scores,q['seen'],q['seen'].any(0),20);check=core.write_submission(out/'recommendations.csv',d,ranks,q['seen']);np.savez_compressed(out/'predictions.npz',scores=scores,rankings=ranks)
    result=dict(status='complete',seed=c['seed'],epochs=c['epochs'],zero_dimensions=12,fit_interactions=80621,historical_queries=3660,checkpoint_exact=True,checkpoint_sha256=core.sha256(ck),prediction_sha256=core.sha256(out/'predictions.npz'),csv_sha256=core.sha256(out/'recommendations.csv'),csv_check=check,data_hashes=d.hashes,source_sha256=core.sha256(__file__),trainer_sha256=core.sha256(base.__file__),config_sha256=core.sha256(a.config),prepared_sha256=c['prepared_sha256'],selected_local_rating4=c['local_rating4'],final_refit_validation_ndcg20=None,seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name());core.dump(out/'complete.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
