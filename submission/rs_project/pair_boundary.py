"""Fit historical pair preferences and apply fixed boundary swaps."""
import argparse,csv,gc,json,os,pickle,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .vae_leaf_shrink import audited_parent
from .personal_rating_refit import source_hashes
from .io_utils import dump


def pair_features(a,b):return np.concatenate([a-b,.5*(a+b)],-1).astype(np.float32)

def reverse(x):
    v=x.copy();v[:,:56]*=-1;return v

def build(z):
    groups=z['groups'];assert (np.diff(groups)>=0).all();ids,begin,counts=np.unique(groups,return_index=True,return_counts=True);xx=[];yy=[];gg=[];ww=[]
    for g,start,count in zip(ids,begin,counts):
        inds=np.arange(start,start+count);order=inds[np.argsort(-z['x'][inds,54],kind='stable')[:50]];pairs=[(order[i],order[i+gap]) for gap in [1,3,5] for i in range(len(order)-gap) if z['y'][order[i]]!=z['y'][order[i+gap]]]
        if not pairs:continue
        a,b=np.array(pairs).T;f=pair_features(z['x'][a],z['x'][b]);y=z['y'][a].astype(np.int8);xx.extend([f,reverse(f)]);yy.extend([y,1-y]);gg.extend([np.full(len(f),g),np.full(len(f),g)]);ww.extend([np.full(len(f),.5/len(f)),np.full(len(f),.5/len(f))])
    x=np.concatenate(xx);y=np.concatenate(yy);g=np.concatenate(gg);w=np.concatenate(ww);w/=w.mean();assert np.isfinite(x).all();assert y.mean()==.5
    return x,y,g,w

def probability(m,x):return .5*(m.predict_proba(x)[:,1]+1-m.predict_proba(reverse(x))[:,1])

def fit_comparator(x,y,w):
    try: from catboost import CatBoostClassifier
    except ImportError:
        import sys
        sys.path.insert(0, '/home/minseok/.local/rs-search-catboost-1.2.10')
        from catboost import CatBoostClassifier
    model=CatBoostClassifier(iterations=600,depth=4,learning_rate=.03,l2_leaf_reg=10,loss_function='Logloss',random_seed=2020,thread_count=2,verbose=False,allow_writing_files=False)
    model.fit(x,y,sample_weight=w)
    return model


def reorder(reference,seen,users,items,features,model):
    scores=reference.copy();ranks=topk(reference,seen,seen.any(0),30)
    lookup=np.full(reference.shape,-1,np.int32);lookup[users,items]=np.arange(len(users))
    pairs=[];keys=[];missing=0
    for user,ranking in enumerate(ranks):
        band=ranking[15:25];indices=lookup[user,band];missing+=int((indices<0).sum())
        for j in range(0,10,2):
            first,second=indices[j:j+2]
            if first>=0 and second>=0:pairs.append((first,second));keys.append((user,j,j+1))
    a,b=np.array(pairs).T;x=pair_features(features[a],features[b]);pred=probability(model,x)
    np.testing.assert_allclose(pred+probability(model,reverse(x)),1,atol=2e-16,rtol=0)
    changed=np.zeros(reference.shape,bool);swaps=0
    for (user,i,j),p in zip(keys,pred):
        if p<=.25:
            a,b=ranks[user,15+i],ranks[user,15+j];scores[user,a],scores[user,b]=reference[user,b],reference[user,a]
            changed[user,[a,b]]=True;swaps+=1
    for user,ranking in enumerate(ranks):
        band=ranking[15:25];np.testing.assert_array_equal(np.sort(scores[user,band]),np.sort(reference[user,band]))
    np.testing.assert_array_equal(scores[~changed],reference[~changed])
    return scores,dict(pairs_swapped=swaps,missing_probability=missing,preserved_band_scores=True,unchanged_outside_band=True,antisymmetric_comparisons=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert os.getenv('SLURM_JOB_ID');c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=False)
    cache,cm,ca=audited_parent(c['calibration_parent'],d);parent,pm,pa=audited_parent(c['score_parent'],d)
    selection=json.loads(Path(c['selection_result']).read_text());assert selection['status']=='passed' and selection['new_global_best'];assert selection['ndcg20']==c['reference_ndcg20']
    inputs={str(a.config.resolve()):sha256(a.config),str(Path(c['reference']).resolve()):sha256(c['reference'])};checks=[];rankers=list(pm['rankers'])
    for stage in ['validation','full']:
        folder=out/stage;folder.mkdir();path=cache/stage/'calibration.npz';assert sha256(path)==ca['artifacts'][str(path.resolve())];inputs[str(path.resolve())]=sha256(path);z=dict(np.load(path))
        assert z['groups'].max()+1==(3050 if stage=='validation' else 3660)
        x,y,g,w=build(z);model=fit_comparator(x,y,w)
        if stage=='validation':
            originalpath=Path(c['selected_model']);assert sha256(originalpath)==selection['model_sha256'];original=pickle.loads(originalpath.read_bytes());np.testing.assert_array_equal(model.get_leaf_values(),original.get_leaf_values());np.testing.assert_array_equal(probability(model,x),probability(original,x));originalpairs=dict(np.load(c['selected_pairs']));
            for key,value in [('x',x),('y',y),('g',g),('w',w)]:np.testing.assert_array_equal(value,originalpairs[key])
            inputs[str(originalpath.resolve())]=sha256(originalpath)
        saved=folder/'calibrator.pkl';saved.write_bytes(pickle.dumps(model));np.testing.assert_array_equal(probability(model,x[:1000]),probability(pickle.loads(saved.read_bytes()),x[:1000]))
        refpath=parent/'scores.npy' if stage=='full' else parent/'validation/predictions.npz';assert sha256(refpath)==pa['artifacts'][str(refpath.resolve())];inputs[str(refpath.resolve())]=sha256(refpath);ref=np.load(refpath) if stage=='full' else np.load(refpath)['scores']
        fit=np.arange(len(d.users)) if stage=='full' else d.train_rows;seen=d.matrix(fit,dtype=bool);score,detail=reorder(ref,seen,z['outer_users'],z['outer_items'],z['outer_x'],model);eligible=~seen&seen.any(0)[None];ranks=topk(score,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks)
        if stage=='validation':
            expected=np.load(c['reference']);np.testing.assert_array_equal(score,expected['scores']);np.testing.assert_array_equal(ranks,expected['rankings']);metric,per=ranking_metrics(ranks,d.targets());ndcg=metric['ndcg@20'];assert ndcg==c['reference_ndcg20'];discount=1/np.log2(np.arange(2,22));manual=np.array([sum(discount[j] for j,i in enumerate(ranks[u]) if i in set(t))/discount[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())]);np.testing.assert_allclose(manual,expected['ndcg'],atol=1e-14,rtol=0)
            baseline=ranking_metrics(topk(ref,seen,seen.any(0)),d.targets())[1];before=np.array([r['ndcg'] for r in baseline]);diff=manual-before;boot=diff[np.random.default_rng(385).integers(len(diff),size=(3000,len(diff)))].mean(1)
            dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,exact_selected_scores_ranks=True,independent_fullsort_scalar_dcg=True,better_users=int((diff>1e-14).sum()),worse_users=int((diff< -1e-14).sum()),delta=float(diff.mean()),ci95_descriptive=np.quantile(boot,[.025,.975]).tolist(),**detail))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,seen)
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[ranks[u]].tolist()
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,csv=csvcheck,no_old_holdout_evaluation=True,unchanged_audited_full_base_reused=True,informative_pair_queries=int(len(np.unique(g))),training_pairs=len(y),**detail))
        rankers.append(dict(checkpoint=str(saved.resolve()),checkpoint_sha256=sha256(saved)));checks.append(dict(stage=stage,comparator_refit_replay_exact=True,**detail));print('REPLAY',stage,detail,flush=True);del z,model,x,y,g,w,score;gc.collect()
    dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=ndcg,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()},exact_selected_validation_replay=True,audited_full_data_caches=True,independent_fullsort_and_dcg=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
