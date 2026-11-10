"""Reproduce selected validation recipes, refit all provided rows, export two CSVs."""
import argparse,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .rerank import context
from .submission_bases import full_context
from .context_models import descriptors
from .context_refit import stats_for
from .personal_rating_refit import arrays,historical,source_hashes
from .consistency_dual import fit_consistency,dual_ridge
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID')
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 a.out.mkdir(parents=True,exist_ok=False);c=json.loads(a.config.read_text());data=load_data('../data');src=Path(__file__).resolve().parents[1];cache=Path(c['features']);meta=json.loads((cache/'features.json').read_text());assert meta['data_hashes']==data.hashes
 parent=Path(c['parent_full']);pm=json.loads((parent/'manifest.json').read_text());assert pm['data_hashes']==data.hashes and pm['fit_interactions']==len(data.users);assert json.loads((parent/'full_audit.json').read_text())['status']=='passed';assert sha256(parent/'scores.npy')==pm['root_scores_sha256']
 valctx=context(data,data.train_rows,data.valid_rows);fullctx=full_context(data);stats=stats_for(data,meta)
 for e in c['exports']:
  out=a.out/e['version'];out.mkdir();inputs=[a.config,cache/'features.json',parent/'manifest.json',parent/'full_audit.json',Path(e['validation_predictions'])]
  inputs+=list(cache.glob('*.npz'))
  if e['method']=='consistency':
   inputs+=[parent/'full_features.npz',parent/'training_features.npz',Path(c['validation_shared']),Path(c['v24_scores']),Path(c['residual_scores'])]+list(Path(c['validation_heads']).glob('*.pt'))
   flat=historical(data,cache,include_last=False);outer=arrays(cache/'outer.npz');head=fit_consistency(data,flat,outer,stats[:3050],descriptors(valctx),out/'validation_heads',Path(c['validation_heads']))
   eligible=~valctx.seen&valctx.active[None];val=.6*transform(arrays(c['validation_shared'])['scores'],eligible,'rrf')+.4*transform(head,eligible,'rrf')
   ref=arrays(e['validation_predictions']);assert np.array_equal(topk(val,valctx.seen,valctx.active),ref['rankings'])
   full=arrays(parent/'full_features.npz');old=arrays(parent/'training_features.npz');flat=historical(data,cache)
   for k in ['groups','labels','users','counts']:np.testing.assert_array_equal(old[k],flat[k])
   flat['features']=old['features'];assert flat['features'].shape[1]==48 and len(flat['users'])==3660
   head=fit_consistency(data,flat,full,stats,descriptors(fullctx),out/'full_heads');np.save(out/'head.npy',head)
   eligible=~fullctx.seen&fullctx.active[None];vm=json.loads(Path(c['v24_scores']).with_name('manifest.json').read_text());assert vm['data_hashes']==data.hashes and sha256(c['v24_scores'])==vm['root_scores_sha256']
   shared=.9*transform(np.load(c['v24_scores']),eligible,'rrf')+.1*transform(np.load(c['residual_scores']),eligible,'rrf');score=.6*transform(shared,eligible,'rrf')+.4*transform(head,eligible,'rrf')
  else:
   val=dual_ridge(torch.as_tensor(valctx.x,device='cuda'));ref=arrays(e['validation_predictions']);np.testing.assert_allclose(val,ref['scores'],atol=5e-6,rtol=1e-5);assert np.array_equal(topk(val,valctx.seen,valctx.active),ref['rankings'])
   score=dual_ridge(torch.as_tensor(fullctx.x,device='cuda'));replay=dual_ridge(torch.as_tensor(fullctx.x,device='cuda'));np.testing.assert_array_equal(score,replay)
  metric=ranking_metrics(topk(val,valctx.seen,valctx.active),data.targets())[0]['ndcg@20'];assert abs(metric-e['validation_ndcg20'])<1e-12
  dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric,exact_validation_ranks=True,full_refit_holdout_score=None))
  np.save(out/'scores.npy',score);checks=write_submission(out/'recommendations.csv',data,topk(score,fullctx.seen,fullctx.active),fullctx.seen);write_submission(out/'replay.csv',data,topk(np.load(out/'scores.npy'),fullctx.seen,fullctx.active),fullctx.seen);assert sha256(out/'recommendations.csv')==sha256(out/'replay.csv')
  dump(out/'input_hashes.json',{str(f.resolve()):sha256(f) for f in inputs})
  m=dict(run_id=a.out.name+'_'+e['version'],status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(src),source_sha256=source_hashes(src),data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),selected_export=e,config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),rankers=[dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)) for path in (out/'full_heads').glob('*.pt')],submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=e['keyword']),checks=checks)})
  dump(out/'manifest.json',m);dump(out/'full_audit.json',dict(status='passed',fit_interactions=len(data.users),csv_replay_exact=True,checks=checks,validation_ndcg20=None));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']))
  print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
