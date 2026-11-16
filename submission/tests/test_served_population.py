"""Independent checkpoint, consensus, fullsort and CSV replay before upload."""
import argparse,csv,json,os
from pathlib import Path
import numpy as np
import torch
from rs_project.data import load_data,sha256
from rs_project.mapped_linear import MappedLinear
from rs_project.served_population import KINDS,predict
from rs_project.served_population_refit import load_inputs,parent_state
from rs_project.future_rare_refit import fixed_scores
from rs_project.submission_bases import full_context
from rs_project.rerank import context
from rs_project.ensemble import transform
from rs_project.io_utils import dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=a.out;m=json.loads((out/'manifest.json').read_text());c=m['config'];d=load_data('../data');assert d.hashes==m['data_hashes'];served=np.isin(np.arange(d.shape[0]),d.test_users);artifacts={};checks=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');q,qp=load_inputs(c,full);ctx=full_context(d) if full else context(d,d.train_rows,d.valid_rows);eligible=~ctx.seen&ctx.active[None];fixed,_=fixed_scores(c,q,ctx,full);reference=np.load(Path(c['parent_reference_full'])/'scores.npy') if full else np.load(c['reference_parent'])['scores'];values=[]
        for kind in KINDS:
            bag=[]
            for seed in c['seeds']:
                path=stage/kind/f'seed{seed}.pt';ck=torch.load(path,map_location='cuda',weights_only=True);model=MappedLinear(d.shape[0],'quadratic').cuda();model.load_state_dict(ck['state']);bag.append(predict(model,q));artifacts[str(path.resolve())]=sha256(path)
                if kind=='served_shared_adapt':
                    original,_=parent_state(c,full,seed);torch.testing.assert_close(model.user_weight,original['user_weight'],atol=0,rtol=0)
                if kind=='served_only':assert torch.count_nonzero(model.user_weight[torch.tensor(~served,device='cuda')])==0
            head=np.mean(bag,0);np.testing.assert_array_equal(head,np.load(stage/kind/'head.npy'));value=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed;value[~served]=reference[~served];values.append(value)
        score=.5*np.mean(values,0)+.5*reference;np.testing.assert_array_equal(score,np.load(stage/'scores.npy'));rank=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20];assert not ctx.seen[np.arange(d.shape[0])[:,None],rank].any();assert ctx.active[rank].all()
        if not full:
            with np.load(c['reference']) as z:np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(rank,z['rankings']);expected=z['ndcg']
            ndcg=[]
            for u,t in enumerate(d.targets()):
                target=set(t);discount=1/np.log2(np.arange(2,22));ndcg.append(sum(discount[j] for j,i in enumerate(rank[u]) if i in target)/discount[:min(len(target),20)].sum())
            np.testing.assert_allclose(ndcg,expected,atol=1e-14,rtol=0);assert abs(np.mean(ndcg)-c['selected_validation_ndcg20'])<1e-12
        else:
            np.testing.assert_array_equal(score,np.load(out/'scores.npy'))
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,uid,ident in zip(rows,d.test_users,d.test_ids):
                movies=list(map(int,row['recommendations'].split()));assert int(row['id'])==ident and len(set(movies))==20;assert movies==d.item_ids[rank[uid]].tolist()
            for name in ['scores.npy','recommendations.csv']:artifacts[str((out/name).resolve())]=sha256(out/name)
        artifacts[str((stage/'scores.npy').resolve())]=sha256(stage/'scores.npy');checks.append(dict(stage=stage.name,exact_checkpoint_score_replay=True,independent_fullsort=True,queries=len(q['users'])));del q
    for p,h in json.loads((out/'input_hashes.json').read_text()).items():assert sha256(p)==h
    dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,full_csv_rows=588,no_fullfit_holdout_evaluation=True,artifacts=artifacts));print('INDEPENDENT_REPLAY_PASSED',flush=True)
if __name__=='__main__':main()
