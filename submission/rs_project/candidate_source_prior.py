"""Shrink a fixed forest toward candidate-source hit frequencies."""
import argparse,csv,gc,json,os,pickle,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .vae_leaf_shrink import audited_parent,forest_logits
from .vae_insert import insert
from .personal_rating_refit import source_hashes
from .io_utils import dump


def fit_priors(features,labels,weights):
    assert features.shape[1]==56 and np.isin(features[:,53],[0.,1.]).all()
    group=features[:,53].astype(np.int64)
    priors=np.array([np.average(labels[group==g],weights=weights[group==g]) for g in [0,1]])
    total=np.bincount(group,weights=weights,minlength=2)
    positive=np.bincount(group,weights=weights*labels,minlength=2)
    np.testing.assert_allclose(priors,positive/total,atol=1e-12,rtol=1e-11)
    return priors,dict(group_rows=np.bincount(group,minlength=2).tolist(),weight=total.tolist(),positive_weight=positive.tolist())


def source_logits(model,features,priors,strength=20.):
    assert features.shape[1]==56 and np.isin(features[:,53],[0.,1.]).all()
    prior=priors[features[:,53].astype(np.int64)];values=[]
    for estimator in model.estimators_:
        leaves=estimator.apply(features);prob=estimator.predict_proba(features)[:,1]
        n=estimator.tree_.weighted_n_node_samples[leaves]
        value=estimator.tree_.value[leaves,0]
        np.testing.assert_allclose(prob,value[:,1]/value.sum(1),atol=1e-14,rtol=1e-14)
        values.append((n*prob+strength*prior)/(n+strength))
    p=np.mean(values,axis=0).clip(1e-12,1-1e-12)
    return np.log(p)-np.log1p(-p)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert os.getenv('SLURM_JOB_ID');c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=False)
    parents={name:audited_parent(c[name],d) for name in ['calibration_parent','forest_parent','anchor_parent','old_insertion_parent','score_parent']}
    parent,pm,pa=parents['score_parent'];selection=json.loads(Path(c['selection_result']).read_text())
    assert selection['status']=='passed' and selection['new_global_best'] and selection['ndcg20']==c['reference_ndcg20']
    assert c['strength']==20.;inputs={str(a.config.resolve()):sha256(a.config),str(Path(c['reference']).resolve()):sha256(c['reference']),str(Path(c['selection_result']).resolve()):sha256(c['selection_result'])};checks=[];rankers=list(pm['rankers'])
    def verified(name,relative):
        root,manifest,audit=parents[name];path=root/relative;assert sha256(path)==audit['artifacts'][str(path.resolve())],path;inputs[str(path.resolve())]=sha256(path);return path
    for stage in ['validation','full']:
        folder=out/stage;folder.mkdir();cachepath=verified('calibration_parent',stage+'/calibration.npz');z=dict(np.load(cachepath));assert z['groups'].max()+1==(3050 if stage=='validation' else 3660)
        checkpoint=verified('forest_parent',stage+'/calibrator.pkl');model=pickle.loads(checkpoint.read_bytes());priors,stats=fit_priors(z['x'],z['y'],z['w']);priorpath=folder/'priors.json';dump(priorpath,dict(priors=priors.tolist(),strength=c['strength'],stats=stats));restored=np.array(json.loads(priorpath.read_text())['priors']);np.testing.assert_array_equal(priors,restored)
        logits=source_logits(model,z['outer_x'],priors,c['strength']);np.testing.assert_array_equal(logits,source_logits(pickle.loads(checkpoint.read_bytes()),z['outer_x'],restored,c['strength']))
        refpath=verified('score_parent','scores.npy' if stage=='full' else 'validation/predictions.npz');anchorpath=verified('anchor_parent','scores.npy' if stage=='full' else 'validation/predictions.npz');oldpath=verified('old_insertion_parent','scores.npy' if stage=='full' else 'validation/predictions.npz')
        reference=np.load(refpath) if stage=='full' else np.load(refpath)['scores'];anchor=np.load(anchorpath) if stage=='full' else np.load(anchorpath)['scores'];old=np.load(oldpath) if stage=='full' else np.load(oldpath)['scores'];control,_=insert(forest_logits(model,z['outer_x']),z['outer_users'],z['outer_items'],z['outer_old'],anchor);np.testing.assert_array_equal(control,old)
        changed,added=insert(logits,z['outer_users'],z['outer_items'],z['outer_old'],anchor);score=reference.astype(np.float64)+(changed.astype(np.float64)-old.astype(np.float64));np.testing.assert_array_equal(score[~added],reference[~added]);fit=np.arange(len(d.users)) if stage=='full' else d.train_rows;seen=d.matrix(fit,dtype=bool);eligible=~seen&seen.any(0)[None];assert eligible[added].all();ranks=topk(score,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks,logits=logits)
        if stage=='validation':
            expected=np.load(c['reference']);np.testing.assert_array_equal(logits,expected['logits']);np.testing.assert_array_equal(score,expected['scores']);np.testing.assert_array_equal(ranks,expected['rankings']);metric,per=ranking_metrics(ranks,d.targets());ndcg=metric['ndcg@20'];assert ndcg==c['reference_ndcg20'];discount=1/np.log2(np.arange(2,22));manual=np.array([sum(discount[j] for j,item in enumerate(ranks[u]) if item in set(t))/discount[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())]);np.testing.assert_allclose(manual,expected['ndcg'],atol=1e-14,rtol=0)
            np.testing.assert_array_equal(priors,np.array(selection['checks']['priors']));dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,priors_logits_scores_ranks_exact=True,independent_weighted_prevalence=True,independent_fullsort_scalar_dcg=True,nonadded_exact=True,source_kind='two_candidate_sources_only'))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,seen)
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[ranks[u]].tolist()
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,refit_source_priors=priors.tolist(),frozen_audited_full_models_reused=True,csv=csvcheck,no_old_holdout_evaluation=True,nonadded_exact=True))
        rankers.append(dict(checkpoint=str(priorpath.resolve()),checkpoint_sha256=sha256(priorpath)));checks.append(dict(stage=stage,priors=priors.tolist(),old_jeffreys_exact=True,checkpoint_exact=True,nonadded_exact=True));print('REPLAY',stage,priors.tolist(),flush=True);del z,model,score;gc.collect()
    dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=ndcg,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts={str(path.resolve()):sha256(path) for path in out.rglob('*') if path.is_file()},exact_selected_validation_replay=True,audited_full_data_caches=True,independent_fullsort_and_dcg=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
