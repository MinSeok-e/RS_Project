"""Selected frozen TabICL contexts and user-heldout features for full-data refit."""
import argparse,gc,json,os,sys,time
from pathlib import Path
import numpy as np,torch
from .data import sha256,load_data
from .top3_tabicl import choose,TabICLClassifier
from .top3_persistence import save_context
from .top3_context_coverage import choose as coverage_choose
from .top3_context_band import choose as band_choose
ROOT=Path('report/submit_top3_20261203')
NAMES=['icl514','icl525','icl567real','icl567permuted','icl581','icl607']+[f'icl530fold{f}' for f in range(5)]
def contexts(z,index):
    if index>=6:
        fold=np.empty(610,int);fold[np.random.default_rng(530).permutation(610)]=np.arange(610)%5;f=index-6;pool=np.flatnonzero(fold[z['groups']%610]!=f);zz={k:z[k][pool] for k in ['groups','y']};ix=pool[choose(zz,{'sampling':'query','rows':16384},2020)];test=np.flatnonzero(fold[z['groups']%610]==f);assert not np.intersect1d(z['groups'][ix]%610,z['groups'][test]%610).size;return ix,test
    c={'sampling':'query','rows':16384}
    if index==1:c={'sampling':'all_queries','positive_cap':2}
    if index==4:return coverage_choose(z,{'seed':2020,'positive_cap':0,'negative_ratio':3},2020),None
    if index==5:return band_choose(z,{'band':50,'positive_cap':2},2020),None
    return choose(z,c,2020),None

def main(index):
    assert os.getenv('SLURM_JOB_ID');start=time.monotonic();torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(2020)
    out=ROOT/'full'/NAMES[index];out.mkdir(parents=True,exist_ok=False);z=dict(np.load(ROOT/'full/features120.npz'));ix,held=contexts(z,index);x=z['x'][ix,60:120];y=z['y'][ix].astype(int);test=z['x'][held,60:120] if held is not None else z['outer_x'][:,60:120]
    if index in [2,3]:
        extra=np.load(ROOT/'full/identifier24.npz');cols=slice(0,12) if index==2 else slice(12,24);x=np.column_stack([x,extra['train'][ix,cols]]);test=np.column_stack([test,extra['outer'][:,cols]])
    np.savez_compressed(out/'context.npz',x=x,y=y,indices=ix,held_rows=held if held is not None else np.array([],int));audit=json.loads(Path('report/round480/model_audit.json').read_text());assert sha256(audit['path'])==audit['sha256'];pa=json.loads(Path('report/round480/package_audit.json').read_text())
    for f,h in pa['source_hashes'].items():assert sha256(Path(pa['package'])/f)==h
    config=dict(n_estimators=2,batch_size=1,n_jobs=2,random_state=2020,device='cuda:0',use_amp=True,use_fa3=False,kv_cache=True,offload_mode='gpu',model_path=audit['path'],allow_auto_download=False);(out/'config.json').write_text(json.dumps(config,indent=2)+'\n');chunk=2048 if index==5 else 8192
    def prediction(model):
        values=[]
        for lo in range(0,len(test),chunk):
            pp=model.predict_proba(test[lo:lo+chunk]);assert np.isfinite(pp).all();np.testing.assert_allclose(pp.sum(1),1,rtol=1e-6,atol=1e-6);values.append(pp[:,1])
        return np.concatenate(values)
    model=TabICLClassifier(**config);model.fit(x,y);save_context(model,out/'classifier.pkl');values=prediction(model);del model;gc.collect();torch.cuda.empty_cache();saved=np.load(out/'context.npz');model=TabICLClassifier.load(out/'classifier.pkl',device='cuda:0');model.fit(saved['x'],saved['y']);np.testing.assert_array_equal(values,prediction(model));np.savez_compressed(out/'probabilities.npz',probability=values,rows=held if held is not None else np.array([],int));del model;gc.collect();torch.cuda.empty_cache()
    if held is None:
        d=load_data('../data');pp=values.astype(np.float64).clip(1e-8,1-1e-8);h=np.full(d.shape,-1e6,np.float64);h[z['outer_users'],z['outer_items']]=np.log(pp)-np.log1p(-pp);np.savez_compressed(out/'head.npz',scores=h)
    r=dict(status='passed',full_historical_queries=3660,training_rows=len(ix),test_rows=len(test),source_sha256=sha256(__file__),feature_sha256=sha256(ROOT/'full/features120.npz'),checkpoint_exact=True,held_user_exclusion=held is not None,foundation_sha256=audit['sha256'],context_sha256=sha256(out/'context.npz'),classifier_sha256=sha256(out/'classifier.pkl'),seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated());(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n');print('COMPLETE',NAMES[index],r,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);a=ap.parse_args();main(a.index)
