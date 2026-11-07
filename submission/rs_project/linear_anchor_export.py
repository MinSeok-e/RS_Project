"""Replay selected linear head checkpoints and blend with the frozen v24 model."""
import argparse,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .rerank import context
from .submission_bases import full_context
from .context_models import ContextLinear,descriptors
from .context_refit import linear_prediction
from .neural_ranker import pack
from .personal_rating_refit import arrays,source_hashes
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump

def replay(data,ctx,full,paths):
    scores=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=False)
        cols=ck.get('feature_columns',list(range(len(ck['mean']))))
        x,_,mask=pack(full['features'][:,cols],None,full['groups'],int(full['groups'].max()),ck['mean'],ck['std'])
        co=torch.as_tensor(np.clip((descriptors(ctx)-ck['context_mean'])/ck['context_std'],-5,5),device='cuda')
        m=ContextLinear(data.shape[0],len(cols),14,True).cuda();m.load_state_dict(ck['state_dict'])
        scores.append(linear_prediction(m,dict(outer=x,outer_mask=mask),co,data.shape,full))
        del m,x;torch.cuda.empty_cache()
    return np.mean(scores,axis=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    c=json.loads(a.config.read_text());data=load_data('../data');a.out.mkdir(parents=True,exist_ok=False)
    parent=Path(c['parent_full']);pm=json.loads((parent/'manifest.json').read_text())
    assert pm['data_hashes']==data.hashes and pm['fit_interactions']==len(data.users)
    assert json.loads((parent/'full_audit.json').read_text())['status']=='passed'
    for item in pm['rankers']:assert sha256(item['checkpoint'])==item['checkpoint_sha256']
    with threadpool_limits(limits=2):
        ctx=context(data,data.train_rows,data.valid_rows);eligible=~ctx.seen&ctx.active[None]
        validation_paths=[Path(x) for x in c['validation_checkpoints']]
        full=arrays(c['validation_features']);head=replay(data,ctx,full,validation_paths)
        np.testing.assert_array_equal(head,arrays(c['validation_head'])['scores'])
        score=(1-c['weight'])*transform(arrays(c['validation_base'])['scores'],eligible,'rrf')+c['weight']*transform(head,eligible,'rrf')
        ref=arrays(c['validation_ensemble']);np.testing.assert_array_equal(score,ref['scores'])
        ranks=topk(score,ctx.seen,ctx.active);np.testing.assert_array_equal(ranks,ref['rankings'])
        value=ranking_metrics(ranks,data.targets())[0]['ndcg@20']
        assert abs(value-c['selected_validation_ndcg20'])<1e-12 and value>=.26678
        dump(a.out/'extraction_audit.json',dict(status='passed',ndcg20=value,exact_checkpoint_replay=True,exact_top20=True))
        ctx=full_context(data);eligible=~ctx.seen&ctx.active[None];full=arrays(parent/'full_features.npz')
        head=replay(data,ctx,full,[Path(x['checkpoint']) for x in pm['rankers']])
        np.testing.assert_array_equal(head,np.load(parent/'head.npy'))
        v24=Path(c['v24_scores']);vm=json.loads(v24.with_name('manifest.json').read_text())
        assert vm['data_hashes']==data.hashes and vm['fit_interactions']==len(data.users) and sha256(v24)==vm['root_scores_sha256']
        score=(1-c['weight'])*transform(np.load(v24),eligible,'rrf')+c['weight']*transform(head,eligible,'rrf')
        np.save(a.out/'scores.npy',score);csv=a.out/'recommendations.csv';checks=write_submission(csv,data,topk(score,ctx.seen,ctx.active),ctx.seen)
        source=Path(__file__).resolve().parents[1]
        m=dict(run_id=a.out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=value,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=pm['rankers'],stage_sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256'])],root_scores=str((a.out/'scores.npy').resolve()),root_scores_sha256=sha256(a.out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str(csv.resolve()),sha256=sha256(csv),parameters=dict(keyword=c['keyword']),checks=checks)})
        dump(a.out/'manifest.json',m);dump(a.out/'full_audit.json',dict(status='passed',checkpoint_replay_exact=True,checks=checks,validation_ndcg20=None))
        paths=validation_paths+[Path(c[k]) for k in ['validation_features','validation_head','validation_base','validation_ensemble','v24_scores']]+[parent/'full_features.npz',parent/'head.npy',a.config]
        dump(a.out/'input_hashes.json',{str(path.resolve()):sha256(path) for path in paths})
    dump(a.out/'complete.json',dict(status='complete',manifest=str((a.out/'manifest.json').resolve())))
    print('COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
