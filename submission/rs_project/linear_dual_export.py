"""Frozen equal-rank blend of list-CE and independent-positive linear bags."""
import argparse,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .linear_anchor_export import replay
from .data import load_data,sha256
from .rerank import context
from .submission_bases import full_context
from .personal_rating_refit import arrays,source_hashes
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump

def blend(heads,base,ctx):
    eligible=~ctx.seen&ctx.active[None]
    h=.5*(transform(heads[0],eligible,'rrf')+transform(heads[1],eligible,'rrf'))
    return .6*transform(base,eligible,'rrf')+.4*transform(h,eligible,'rrf')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    c=json.loads(a.config.read_text());data=load_data('../data');a.out.mkdir(parents=True,exist_ok=False)
    sources=[];rankers=[];inputs=[a.config,Path(c['validation_features']),Path(c['validation_base']),Path(c['validation_ensemble']),Path(c['v24_scores']),Path(c['full_residual'])]
    with threadpool_limits(limits=2):
        ctx=context(data,data.train_rows,data.valid_rows);full=arrays(c['validation_features']);heads=[]
        for part in c['heads']:
            paths=[Path(x) for x in part['validation_checkpoints']];head=replay(data,ctx,full,paths)
            np.testing.assert_array_equal(head,arrays(part['validation_head'])['scores']);heads.append(head)
            inputs+=paths+[Path(part['validation_head'])]
        score=blend(heads,arrays(c['validation_base'])['scores'],ctx);ref=arrays(c['validation_ensemble'])
        np.testing.assert_array_equal(score,ref['scores']);ranks=topk(score,ctx.seen,ctx.active);np.testing.assert_array_equal(ranks,ref['rankings'])
        value=ranking_metrics(ranks,data.targets())[0]['ndcg@20']
        assert abs(value-c['selected_validation_ndcg20'])<1e-12 and value>=.26678
        dump(a.out/'extraction_audit.json',dict(status='passed',ndcg20=value,exact_checkpoint_replay=True,exact_top20=True))
        ctx=full_context(data);heads=[]
        for part in c['heads']:
            root=Path(part['full']);pm=json.loads((root/'manifest.json').read_text())
            assert pm['data_hashes']==data.hashes and pm['fit_interactions']==len(data.users)
            assert json.loads((root/'full_audit.json').read_text())['status']=='passed'
            for x in pm['rankers']:assert sha256(x['checkpoint'])==x['checkpoint_sha256']
            full=arrays(root/'full_features.npz');head=replay(data,ctx,full,[Path(x['checkpoint']) for x in pm['rankers']])
            np.testing.assert_array_equal(head,np.load(root/'head.npy'));heads.append(head)
            rankers+=pm['rankers'];sources.append(dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']))
            inputs += [root/'manifest.json',root/'head.npy',root/'full_features.npz']
        eligible=~ctx.seen&ctx.active[None];v24=Path(c['v24_scores']);vm=json.loads(v24.with_name('manifest.json').read_text())
        assert vm['data_hashes']==data.hashes and vm['fit_interactions']==len(data.users) and sha256(v24)==vm['root_scores_sha256']
        base=.9*transform(np.load(v24),eligible,'rrf')+.1*transform(np.load(c['full_residual']),eligible,'rrf')
        score=blend(heads,base,ctx);np.save(a.out/'scores.npy',score);csv=a.out/'recommendations.csv'
        checks=write_submission(csv,data,topk(score,ctx.seen,ctx.active),ctx.seen)
        source=Path(__file__).resolve().parents[1]
        m=dict(run_id=a.out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=value,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=rankers,stage_sources=sources,root_scores=str((a.out/'scores.npy').resolve()),root_scores_sha256=sha256(a.out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str(csv.resolve()),sha256=sha256(csv),parameters=dict(keyword=c['keyword']),checks=checks)})
        dump(a.out/'manifest.json',m);dump(a.out/'input_hashes.json',{str(path.resolve()):sha256(path) for path in inputs})
        dump(a.out/'full_audit.json',dict(status='passed',checkpoint_replay_exact=True,checks=checks,validation_ndcg20=None))
    dump(a.out/'complete.json',dict(status='complete',manifest=str((a.out/'manifest.json').resolve())))
    print('COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
