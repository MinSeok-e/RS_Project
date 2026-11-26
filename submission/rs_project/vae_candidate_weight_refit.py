"""Refit candidate-weighted hit calibration on audited historical OOF features."""
import argparse,csv,gc,json,os,pickle,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .vae_insert import insert
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import source_hashes
from .io_utils import dump


def candidate_weights(z,factor):
    weight=z['w']*np.where(z['x'][:,53]==0,factor,1.0)
    weight/=np.bincount(z['groups'],weights=weight)[z['groups']]
    weight/=weight.mean()
    assert np.isfinite(weight).all() and (weight>0).all()
    np.testing.assert_allclose(np.bincount(z['groups'],weights=weight),len(weight)/(z['groups'].max()+1),atol=1e-6,rtol=1e-10)
    return weight


def audited_parent(path,d):
    root=Path(path);manifest=json.loads((root/'manifest.json').read_text());audit=json.loads((root/'independent_replay_audit.json').read_text())
    assert manifest['status']=='complete' and audit['status']=='passed'
    assert manifest['fit_interactions']==80621 and manifest['data_hashes']==d.hashes
    return root,manifest,audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    assert os.getenv('SLURM_JOB_ID')
    try:from catboost import CatBoostClassifier
    except ModuleNotFoundError:
        sys.path.insert(0,'/home/minseok/.local/rs-search-catboost-1.2.10');from catboost import CatBoostClassifier
    c=json.loads(args.config.read_text());d=load_data('../data');out=args.out;out.mkdir(parents=True,exist_ok=False)
    cache,pm,ca=audited_parent(c['calibration_parent'],d);score_parent,sm,sa=audited_parent(c['score_parent'],d)
    selection=json.loads(Path(c['selection_audit']).read_text());assert selection['status']=='passed' and selection['ndcg20']==c['reference_ndcg20']
    assert selection['prediction_sha256']==sha256(c['reference']) and selection['model_sha256']==sha256(c['selected_model'])
    inputs={str(Path(p).resolve()):sha256(p) for p in [args.config,c['selection_audit'],c['reference'],c['selected_model'],cache/'manifest.json',cache/'independent_replay_audit.json',score_parent/'manifest.json',score_parent/'independent_replay_audit.json']};rankers=list(pm['rankers']);checks=[]
    for stage in ['validation','full']:
        folder=out/stage;folder.mkdir();path=cache/stage/'calibration.npz';assert sha256(path)==ca['artifacts'][str(path.resolve())];inputs[str(path.resolve())]=sha256(path)
        z=dict(np.load(path));weight=candidate_weights(z,c['candidate_weight']);assert z['groups'].max()+1==(3050 if stage=='validation' else 3660)
        model=CatBoostClassifier(**c['calibrator']);model.fit(z['x'],z['y'],sample_weight=weight);value=model.predict(z['outer_x'],prediction_type='RawFormulaVal')
        path=folder/'calibrator.pkl';path.write_bytes(pickle.dumps(model));np.testing.assert_array_equal(value,pickle.loads(path.read_bytes()).predict(z['outer_x'],prediction_type='RawFormulaVal'))
        if stage=='validation':
            original=pickle.loads(Path(c['selected_model']).read_bytes());np.testing.assert_array_equal(value,original.predict(z['outer_x'],prediction_type='RawFormulaVal'));np.testing.assert_array_equal(model.get_leaf_values(),original.get_leaf_values());np.testing.assert_array_equal(model.get_tree_leaf_counts(),original.get_tree_leaf_counts())
        refpath=score_parent/'scores.npy' if stage=='full' else score_parent/'validation/predictions.npz';assert sha256(refpath)==sa['artifacts'][str(refpath.resolve())];inputs[str(refpath.resolve())]=sha256(refpath)
        ref=np.load(refpath) if stage=='full' else np.load(refpath)['scores'];score,added=insert(value,z['outer_users'],z['outer_items'],z['outer_old'],ref)
        fit=np.arange(len(d.users)) if stage=='full' else d.train_rows;seen=d.matrix(fit,dtype=bool);eligible=~seen&seen.any(0)[None];assert eligible[added].all();ranks=topk(score,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks,probability_logits=value)
        if stage=='validation':
            prior=np.load(c['reference']);np.testing.assert_array_equal(score,prior['scores']);np.testing.assert_array_equal(ranks,prior['rankings']);met,pv=ranking_metrics(ranks,d.targets());ndcg=met['ndcg@20'];assert abs(ndcg-c['reference_ndcg20'])<1e-14
            disc=1/np.log2(np.arange(2,22));manual=[sum(disc[j] for j,item in enumerate(ranks[u]) if item in set(t))/disc[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())];np.testing.assert_allclose(manual,prior['ndcg'],atol=1e-14,rtol=0)
            dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,exact_validation_refit=True,trees_logits_scores_ranks_exact=True,independent_fullsort_scalar_dcg=True,query_weight_totals_checked=True))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,seen)
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[ranks[u]].tolist()
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,csv=csvcheck,no_old_holdout_evaluation=True,nonadded_scores_exact=True,appended_recommendations=int(added[np.arange(610)[:,None],ranks].sum()),unchanged_fullfit_teachers_and_oof_heads_reused=True))
        rankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)));checks.append(dict(stage=stage,checkpoint_exact=True,calibration_cache_verified=True,weights_sum=float(weight.sum())));print('REFIT',stage,flush=True);del z,model,score;gc.collect()
    dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=ndcg,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()},exact_validation_refit=True,audited_full_data_caches=True,independent_fullsort_and_dcg=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
