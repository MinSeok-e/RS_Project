"""Full-history contexts for the two frozen selected Mitra prediction heads."""
import argparse,gc,json,os,pickle,time
from pathlib import Path
import numpy as np,torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from . import top3_mitra as core
from .top3_cohort import draw
from .data import load_data,sha256
ROOT=Path('report/submit_top3_20261203')
def main(index):
    assert os.getenv('SLURM_JOB_ID');start=time.monotonic();torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.enable_mem_efficient_sdp(False);torch.manual_seed(2020)
    name='mitra726' if index==0 else 'mitra684';out=ROOT/'full'/name;out.mkdir(parents=True,exist_ok=False);z=dict(np.load(ROOT/'full/features120.npz'));d=load_data('../data');tasks=[]
    if index==0:
        seen=d.matrix(np.arange(len(d.users)),dtype=np.float64);active=seen.any(0);profile=normalize(sparse.csr_matrix(seen[:,active]/np.sqrt(seen[:,active].sum(0)))).tocsr()
        with threadpool_limits(limits=2):
            svd=TruncatedSVD(n_components=32,n_iter=7,random_state=2020).fit(profile);emb=normalize(svd.transform(profile));km=KMeans(n_clusters=16,n_init=10,random_state=2020).fit(emb)
        path=out/'geometry.pkl';path.write_bytes(pickle.dumps(dict(svd=svd,model=km,active=active)));saved=pickle.loads(path.read_bytes());np.testing.assert_array_equal(emb,normalize(saved['svd'].transform(profile)));assign=saved['model'].predict(emb);np.testing.assert_array_equal(assign,km.predict(emb));outer=assign[z['outer_users']];counts=np.bincount(z['groups']);pos=np.bincount(z['groups'],weights=z['y']);valid=(pos>0)&(counts-pos>=7)
        for cohort in range(16):
            ordered=np.argsort(np.square(emb-km.cluster_centers_[cohort]).sum(1),kind='stable');near=64
            while np.count_nonzero(valid&np.isin(np.arange(len(counts))%610,ordered[:near]))<128:near+=32;assert near<=610
            pool=np.flatnonzero(np.isin(z['groups']%610,ordered[:near]));ix=draw(z,pool,1024,2020+cohort);ix=np.random.default_rng(2220+cohort).permutation(ix);rows=np.flatnonzero(outer==cohort);tasks.append((cohort,ix,rows))
    else:tasks=[(0,core.choose(z,2048,2020),np.arange(len(z['outer_users'])))]
    contexts=[];coverage=np.zeros(len(z['outer_users']),int)
    for cohort,ix,rows in tasks:
        cols=np.arange(60,120);x=z['x'][ix][:,cols].astype(np.float32);keep=np.ptp(x,axis=0)>0;cols=cols[keep];x=np.ascontiguousarray(x[:,keep]);y=z['y'][ix].astype(np.int64);test=np.ascontiguousarray(z['outer_x'][rows][:,cols],dtype=np.float32);p=out/f'context{cohort}.npz';np.savez_compressed(p,x=x,y=y,indices=ix,outer_rows=rows,columns=cols);contexts.append((p,test));coverage[rows]+=1
    assert (coverage==1).all();code,cached,official=core.official();weights=Path('report/round681/classifier');wa=json.loads(Path('report/round681/classifier_audit.json').read_text())
    for f in wa['files']:assert sha256(f['path'])==f['sha256']
    chunk=json.loads(Path('submission/configs/top3_foundations.json').read_text())['Mitra']['predict_chunk'];values=[]
    for repeat in range(2):
        model=code.Tab2D.from_pretrained(str(weights),device='cpu').cuda().eval()
        for sub in model.modules():
            if hasattr(sub,'use_flash_attn'):sub.use_flash_attn=False
        result=np.full(len(z['outer_users']),np.nan,np.float32)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for path,test in contexts:
                cc=np.load(path);x,y,rows=cc['x'],cc['y'],cc['outer_rows']
                if not len(rows):continue
                if hasattr(model,'_sc_store'):del model._sc_store
                canonical=model(*core.inputs(x,y,test[:chunk])).float().cpu().numpy();model._sc_enabled=True;replay=cached(model,*core.inputs(x,y,test[:chunk])).float().cpu().numpy();np.testing.assert_array_equal(canonical,replay);parts=[]
                for lo in range(0,len(test),chunk):
                    logits=cached(model,*core.inputs(x,y,test[lo:lo+chunk]))[0,:,:2].float();assert torch.isfinite(logits).all();parts.append((logits[:,1]-logits[:,0]).cpu().numpy())
                result[rows]=np.concatenate(parts);print('MITRA',name,repeat,path.name,len(rows),flush=True)
        values.append(result);del model;gc.collect();torch.cuda.empty_cache()
    np.testing.assert_array_equal(*values);assert np.isfinite(values[0]).all();h=np.full(d.shape,-1e6,np.float64);h[z['outer_users'],z['outer_items']]=values[0];np.savez_compressed(out/'head.npz',scores=h);r=dict(status='passed',checkpoint_exact=True,canonical_cached_exact=True,source_sha256=sha256(__file__),foundation_audit_sha256=sha256('report/round681/classifier_audit.json'),official=official,full_interactions=len(d.users),historical_queries=3660,context_hashes={str(p):sha256(p) for p,_ in contexts},seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated());(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n');print('COMPLETE',name,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);a=ap.parse_args();main(a.index)
