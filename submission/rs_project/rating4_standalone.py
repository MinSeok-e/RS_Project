"""Fixed standalone exports of the three archived high-rating validation leaders.

Query architecture and historical CF features are the published v24 components.
Only the selected objective, seed and epoch are changed; there is no score blend.
"""
import argparse,gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .personal_rating_refit import historical,arrays,prepare,infer,score_matrix
from .query_tabular import TabularQueryRanker
from .rating_targets import weighted_member_ce
from .evaluation import topk,write_submission

ARCH=dict(hidden=128,members=8,embedding='raw',context=True,dropout=.1)

def setup():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)

def dump(p,x):
    Path(p).write_text(json.dumps(x,indent=2)+'\n')

def build(config,full):
    d=load_data('../data');root=Path(config['historical_features']);flat=historical(d,root,include_last=full)
    if full:
        folder=Path(config['full_feature_directory']);m=json.loads((folder/'complete.json').read_text());assert m['data_hashes']==d.hashes and m['fit_interactions']==len(d.users);assert sha256(folder/'full_features.npz')==m['details']['full_feature_sha256'];query=arrays(folder/'full_features.npz');fitrows=np.arange(len(d.users))
    else:query=arrays(root/'outer.npz');fitrows=d.train_rows
    assert 'labels' not in query
    q=prepare(flat,query);ratings=np.zeros(q['truth'].shape,np.float32);offset=0
    for j,n in enumerate(flat['groups']):ratings[j,:n]=flat['ratings'][offset:offset+n];offset+=n
    np.testing.assert_array_equal(ratings>0,q['truth'].cpu().numpy()>0);assert offset==len(flat['ratings'])
    q.update(ratings=torch.as_tensor(ratings,device='cuda'),outer_users=query['users'],outer_items=query['items'],shape=d.shape,seen=d.matrix(fitrows,dtype=bool),data_hashes=d.hashes,fit_interactions=len(fitrows),historical_queries=len(flat['users']),feature_sources={r['path']:r['sha256'] for r in flat['checks']},full_feature_sha256=sha256(Path(config['full_feature_directory'])/'full_features.npz') if full else sha256(root/'outer.npz'))
    assert not q['seen'][q['outer_users'],q['outer_items']].any()
    del flat,query,ratings;gc.collect();return d,q

def cpu_q(q):return {k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in q.items()}
def gpu_q(q):
    for k in ['train','truth','mask','outer','outer_mask','ratings']:q[k]=q[k].cuda()
    return q

def model(q):return TabularQueryRanker(q['train'].shape[-1],q['knots'],**ARCH).cuda()
def predict(m,q):
    m.eval()
    with torch.no_grad():v=torch.cat([m(q['outer'][j:j+32],q['outer_mask'][j:j+32]) for j in range(0,len(q['outer']),32)])[q['outer_mask']].cpu().numpy()
    s=np.full(q['shape'],-1e6,np.float32);s[q['outer_users'],q['outer_items']]=v;return s

def objective(first,ratings,mode,second=None):
    if mode=='liked4':return weighted_member_ce(first,(ratings>=4).to(ratings.dtype))
    if mode=='power4':return weighted_member_ce(first,(ratings/5).pow(4))
    assert mode=='rating_rdrop' and second is not None
    weights=(ratings/5).pow(4);weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-8);weights=weights[...,None];valid=ratings.sum(1)>0
    lp=first.log_softmax(1);lq=second.log_softmax(1);a=-(lp*weights).sum(1)[valid].mean();b=-(lq*weights).sum(1)[valid].mean();kl=.5*((lp.exp()-lq.exp())*(lp-lq)).sum(1)[valid].mean();return .5*(a+b)+.1*kl

def train(q,c):
    torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);m=model(q);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);trace=[]
    for epoch in range(1,c['epochs']+1):
        m.train();order=rng.permutation(len(q['train']));losses=[]
        for start in range(0,len(order),16):
            ix=torch.as_tensor(order[start:start+16],device='cuda');first=m.components(q['train'][ix],q['mask'][ix]);second=m.components(q['train'][ix],q['mask'][ix]) if c['mode']=='rating_rdrop' else None;loss=objective(first,q['ratings'][ix],c['mode'],second);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
        trace.append(float(np.mean(losses)))
        if epoch%5==0:print('EPOCH',c['mode'],epoch,trace[-1],flush=True)
    return m,trace

def main():
    setup();ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--prepared',required=True);ap.add_argument('--prepare',action='store_true');ap.add_argument('--out');a=ap.parse_args();c=json.loads(Path(a.config).read_text())
    if a.prepare:
        _,q=build(c,True);torch.save(cpu_q(q),a.prepared);print('PREPARED',q['historical_queries'],q['fit_interactions']);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();q=gpu_q(torch.load(a.prepared,map_location='cpu',weights_only=False));d=load_data('../data');assert q['data_hashes']==d.hashes and q['fit_interactions']==80621;assert sha256(a.prepared)==c['prepared_sha256']
    reuse=c.get('reuse_checkpoint');trace=[]
    if reuse:
        assert sha256(reuse)==c['reuse_checkpoint_sha256'];ck=torch.load(reuse,map_location='cpu',weights_only=False);assert ck['seed']==c['seed'];assert ck['config']['rating_epochs']==c['epochs'];assert ck['config']['rating_power']==4;np.testing.assert_array_equal(ck['mean'],q['mean']);np.testing.assert_array_equal(ck['std'],q['std']);m=model(q);m.load_state_dict(ck['state_dict'])
    else:m,trace=train(q,c)
    scores=predict(m,q);weights=out/'model.pt';torch.save(dict(state_dict={k:v.cpu() for k,v in m.state_dict().items()},config=c,mean=q['mean'],std=q['std'],knots=q['knots'],trace=trace,data_hashes=d.hashes,fit_interactions=80621),weights);del m;gc.collect();torch.cuda.empty_cache();ck=torch.load(weights,map_location='cpu',weights_only=False);m=model(q);m.load_state_dict(ck['state_dict']);np.testing.assert_array_equal(scores,predict(m,q))
    ranks=topk(scores,q['seen'],q['seen'].any(0),20);csv=out/'recommendations.csv';check=write_submission(csv,d,ranks,q['seen']);np.savez_compressed(out/'predictions.npz',scores=scores,rankings=ranks)
    if c.get('reuse_scores'):
        assert sha256(c['reuse_scores'])==c['reuse_scores_sha256'];old=np.load(c['reuse_scores']);np.testing.assert_array_equal(ranks,topk(old,q['seen'],q['seen'].any(0),20))
    result=dict(status='complete',model=c['mode'],seed=c['seed'],epochs=c['epochs'],fit_interactions=80621,historical_queries=q['historical_queries'],checkpoint_exact=True,checkpoint_sha256=sha256(weights),csv_sha256=sha256(csv),csv_check=check,validation_ndcg20=None,selected_local_rating4=c['local_rating4'],data_hashes=d.hashes,reused_full_checkpoint=bool(reuse),seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),source_sha256=sha256(__file__),config_sha256=sha256(a.config),prepared_sha256=sha256(a.prepared));dump(out/'complete.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
