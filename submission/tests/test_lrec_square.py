"""Independent NumPy solution, actual normal equations, ranking and CSV replay."""
import argparse, json, os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data, sha256
from rs_project.io_utils import dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2)
    out=a.out;m=json.loads((out/'manifest.json').read_text());c=m['config'];d=load_data('../data');checks=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');rows=np.arange(len(d.users)) if full else d.train_rows;x=d.matrix(rows);active=np.flatnonzero(x.any(0));xa=x[:,active];ck=torch.load(stage/'model.pt',map_location='cpu',weights_only=False)
        assert ck['fit_interactions']==len(rows) and ck['data_hashes']==d.hashes;np.testing.assert_array_equal(active,ck['active']);w=ck['weight'].numpy();reg=c['regularization']
        expected=np.linalg.solve(xa@xa.T+reg*np.eye(len(xa)),((2*xa-1)@xa.T).T).T
        np.testing.assert_allclose(w,expected,rtol=0,atol=1e-12);gradient=((w@xa-(2*xa-1))@xa.T+reg*w)/len(xa);assert np.abs(gradient).max()<1e-11
        s=np.load(stage/'component.npy');np.testing.assert_allclose(s[:,active],(expected@xa).astype(np.float32),rtol=2e-7,atol=1e-7)
        eligible=(x==0)&x.any(0)[None];rrf=np.zeros(d.shape,np.float32);items=np.arange(d.shape[1]);rankings=[]
        for u in range(len(x)):
            ix=items[eligible[u]];order=ix[np.lexsort((ix,-s[u,ix]))];rrf[u,order]=1/(60+np.arange(1,len(order)+1,dtype=np.float32))
        base=np.load(Path(c['parent_reference_full'])/'scores.npy') if full else np.load(c['reference_parent'])['scores'];score=(1-c['component_weight'])*base+c['component_weight']*rrf
        np.testing.assert_array_equal(score,np.load(stage/'scores.npy'))
        for u in range(len(x)):
            ix=items[eligible[u]];rankings.append(ix[np.lexsort((ix,-score[u,ix]))][:20])
        rankings=np.asarray(rankings)
        if full:
            np.testing.assert_array_equal(score,np.load(out/'scores.npy'))
            import csv
            with (out/'recommendations.csv').open() as f:csvrows=list(csv.DictReader(f))
            assert len(csvrows)==len(d.test_ids)
            for r,uid,u in zip(csvrows,d.test_ids,d.test_users):
                assert int(r['id'])==uid;actual=list(map(int,r['recommendations'].split()));assert actual==d.item_ids[rankings[u]].tolist();assert len(set(actual))==20 and not x[u,rankings[u]].any()
        else:
            with np.load(c['reference']) as z:np.testing.assert_array_equal(rankings,z['rankings'])
            discounts=1/np.log2(np.arange(2,22));ndcgs=[discounts[np.isin(r,t)].sum()/discounts[:min(len(t),20)].sum() for r,t in zip(rankings,d.targets())];assert abs(np.mean(ndcgs)-c['selected_validation_ndcg20'])<1e-12
        checks.append(dict(full=full,numpy_solution=True,normal_equation_gradient=float(np.abs(gradient).max()),independent_stable_rrf_and_ranks=True))
    artifacts={str(f.resolve()):sha256(f) for f in out.rglob('*') if f.is_file() and f.name not in ['independent_replay_audit.json']}
    dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts=artifacts));print('INDEPENDENT REPLAY PASSED',flush=True)

if __name__=='__main__':main()
