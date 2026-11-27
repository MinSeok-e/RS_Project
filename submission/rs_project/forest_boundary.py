"""Fixed 75-percent forest-agreement swaps within recommendation ranks16..25."""
import argparse,csv,gc,json,os,pickle,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .vae_leaf_shrink import audited_parent
from .personal_rating_refit import source_hashes
from .io_utils import dump


def tree_probabilities(model,features):
    values=[]
    for tree in model.estimators_:
        leaves=tree.apply(features);p=tree.predict_proba(features)[:,1]
        weight=tree.tree_.weighted_n_node_samples[leaves]
        values.append((weight*p+0.5)/(weight+1.0))
    return np.stack(values)


def reorder(reference,seen,users,items,probabilities):
    scores=reference.copy();ranks=topk(reference,seen,seen.any(0),30)
    lookup=np.full(reference.shape,-1,np.int32);lookup[users,items]=np.arange(len(users))
    changed=np.zeros(reference.shape,bool);pairs=missing=0
    for user,ranking in enumerate(ranks):
        band=ranking[15:25];indices=lookup[user,band];missing+=int((indices<0).sum())
        for j in range(0,10,2):
            first,second=indices[j:j+2]
            if first<0 or second<0:continue
            vote=np.mean((probabilities[:,second]>probabilities[:,first])+0.5*(probabilities[:,second]==probabilities[:,first]))
            if vote>=0.75:
                a,b=band[j:j+2];scores[user,a],scores[user,b]=reference[user,b],reference[user,a]
                changed[user,[a,b]]=True;pairs+=1
        np.testing.assert_array_equal(np.sort(scores[user,band]),np.sort(reference[user,band]))
    np.testing.assert_array_equal(scores[~changed],reference[~changed])
    return scores,dict(pairs_swapped=pairs,missing_probability=missing,preserved_band_scores=True,unchanged_outside_band=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert os.getenv('SLURM_JOB_ID');c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=False)
    cache,cm,ca=audited_parent(c['calibration_parent'],d);parent,pm,pa=audited_parent(c['score_parent'],d);forest,fm,fa=audited_parent(c['forest_parent'],d)
    selection=json.loads(Path(c['selection_result']).read_text());assert selection['status']=='passed' and selection['new_global_best'];assert selection['ndcg20']==c['reference_ndcg20']
    inputs={str(a.config.resolve()):sha256(a.config),str(Path(c['reference']).resolve()):sha256(c['reference'])};checks=[];rankers=list(pm['rankers'])
    for stage in ['validation','full']:
        folder=out/stage;folder.mkdir();path=cache/stage/'calibration.npz';assert sha256(path)==ca['artifacts'][str(path.resolve())];inputs[str(path.resolve())]=sha256(path);z=dict(np.load(path))
        assert z['groups'].max()+1==(3050 if stage=='validation' else 3660)
        modelpath=forest/stage/'calibrator.pkl';assert sha256(modelpath)==fa['artifacts'][str(modelpath.resolve())];inputs[str(modelpath.resolve())]=sha256(modelpath);model=pickle.loads(modelpath.read_bytes());probs=tree_probabilities(model,z['outer_x'])
        saved=folder/'calibrator.pkl';saved.write_bytes(pickle.dumps(model));np.testing.assert_array_equal(probs,tree_probabilities(pickle.loads(saved.read_bytes()),z['outer_x']))
        refpath=parent/'scores.npy' if stage=='full' else parent/'validation/predictions.npz';assert sha256(refpath)==pa['artifacts'][str(refpath.resolve())];inputs[str(refpath.resolve())]=sha256(refpath);ref=np.load(refpath) if stage=='full' else np.load(refpath)['scores']
        fit=np.arange(len(d.users)) if stage=='full' else d.train_rows;seen=d.matrix(fit,dtype=bool);score,detail=reorder(ref,seen,z['outer_users'],z['outer_items'],probs);eligible=~seen&seen.any(0)[None];ranks=topk(score,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks)
        if stage=='validation':
            expected=np.load(c['reference']);np.testing.assert_array_equal(score,expected['scores']);np.testing.assert_array_equal(ranks,expected['rankings']);metric,per=ranking_metrics(ranks,d.targets());ndcg=metric['ndcg@20'];assert ndcg==c['reference_ndcg20'];discount=1/np.log2(np.arange(2,22));manual=np.array([sum(discount[j] for j,i in enumerate(ranks[u]) if i in set(t))/discount[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())]);np.testing.assert_allclose(manual,expected['ndcg'],atol=1e-14,rtol=0)
            baseline=ranking_metrics(topk(ref,seen,seen.any(0)),d.targets())[1];before=np.array([r['ndcg'] for r in baseline]);diff=manual-before;boot=diff[np.random.default_rng(385).integers(len(diff),size=(3000,len(diff)))].mean(1)
            dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,exact_selected_scores_ranks=True,independent_fullsort_scalar_dcg=True,better_users=int((diff>1e-14).sum()),worse_users=int((diff< -1e-14).sum()),delta=float(diff.mean()),ci95_descriptive=np.quantile(boot,[.025,.975]).tolist(),**detail))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,seen)
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[ranks[u]].tolist()
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,csv=csvcheck,no_old_holdout_evaluation=True,unchanged_audited_full_model_reused=True,**detail))
        rankers.append(dict(checkpoint=str(saved.resolve()),checkpoint_sha256=sha256(saved)));checks.append(dict(stage=stage,model_probability_replay_exact=True,**detail));print('REPLAY',stage,detail,flush=True);del z,model,probs,score;gc.collect()
    dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=ndcg,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()},exact_selected_validation_replay=True,audited_full_data_caches=True,independent_fullsort_and_dcg=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
