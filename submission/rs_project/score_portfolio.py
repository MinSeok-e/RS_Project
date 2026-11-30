"""Reproducible nonnegative blend of submitted full-data predictors."""
import argparse,json,os,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import source_hashes
from .vae_leaf_shrink import audited_parent
from .io_utils import dump

def normalize(score,eligible,method):
    if method=='raw':return score.astype(np.float64)
    assert method=='rrf';known=eligible&(score!=-1e6);order=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable');rank=np.empty(order.shape,np.int32);np.put_along_axis(rank,order,np.broadcast_to(np.arange(1,score.shape[1]+1),score.shape),axis=1);value=1/(60+rank.astype(np.float32));value[~known]=0;return value.astype(np.float64)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();assert os.getenv('SLURM_JOB_ID');c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=False);selection=json.loads(Path(c['selection_result']).read_text());assert selection['status']=='passed' and selection['new_best'];assert selection['ndcg20']==c['reference_ndcg20'];parents=[audited_parent(v['parent'],d) for v in c['inputs']];assert abs(sum(v['weight'] for v in c['inputs'])-1)<1e-12;inputs={str(a.config.resolve()):sha256(a.config)};rankers=[];stages=[]
    for root,m,au in parents:
        rankers.extend(m.get('rankers',[]));stages.extend([dict(source_root=m['source_root'],source_sha256=m['source_sha256']),*m.get('stage_sources',[])])
    for stage in ['validation','full']:
        folder=out/stage;folder.mkdir();rows=d.train_rows if stage=='validation' else np.arange(len(d.users));seen=d.matrix(rows,dtype=bool);eligible=~seen&seen.any(0)[None];s=None
        for cfg,(root,m,au) in zip(c['inputs'],parents):
            path=Path(cfg['validation']) if stage=='validation' else Path(m['root_scores']);expected=cfg['validation_sha256'] if stage=='validation' else m['root_scores_sha256'];assert sha256(path)==expected
            if stage=='full':assert au['artifacts'][str(path.resolve())]==expected
            x=np.load(path)['scores'] if path.suffix=='.npz' else np.load(path);assert x.shape==d.shape and np.isfinite(x).all();term=cfg['weight']*normalize(x,eligible,cfg['normalization']);s=term if s is None else s+term;inputs[str(path.resolve())]=expected
        ranks=topk(s,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,s,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=s,rankings=ranks)
        if stage=='validation':
            expected=np.load(c['reference']);np.testing.assert_array_equal(s,expected['scores']);np.testing.assert_array_equal(ranks,expected['rankings']);metric,per=ranking_metrics(ranks,d.targets());assert metric['ndcg@20']==c['reference_ndcg20'];np.testing.assert_allclose(np.array([v['ndcg'] for v in per]),expected['ndcg'],atol=1e-14,rtol=0);dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric['ndcg@20'],exact_selected_validation_scores_ranks=True,independent_fullsort_dcg=True,selected_on_reused_validation=True,user_crossfit_ndcg20=selection['user_crossfit_ndcg20']))
        else:
            np.save(out/'scores.npy',s);csvcheck=write_submission(out/'recommendations.csv',d,ranks,seen);dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,all_parents_full_fit_and_audited=True,new_training_required=False,csv=csvcheck,no_old_holdout_evaluation=True))
        print('REPLAY',stage,flush=True)
    rankers=list({v['checkpoint']:v for v in rankers}.values());stages=list({v['source_root']:v for v in stages}.values());source=Path(__file__).resolve().parents[1];manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,selected_validation_ndcg20=c['reference_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)});dump(out/'manifest.json',manifest);dump(out/'input_hashes.json',inputs);dump(out/'independent_replay_audit.json',dict(status='passed',artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()},exact_validation_replay=True,parents_reused=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
