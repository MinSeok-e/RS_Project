"""Context-dependent empirical priors for candidate-source forest calibration."""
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


from scipy.special import expit
from scipy.optimize import minimize

def design(context,source,mean,std,kind):
    v=((context-mean)/std).clip(-8,8);s=source[:,None];intercepts=np.column_stack([1-source,source])
    if kind=='source_context_shared':return np.column_stack([intercepts,v])
    if kind=='source_context_quadratic':v=np.column_stack([v,v*v])
    return np.column_stack([intercepts,(1-s)*v,s*v])

def aggregate(z):
    cells=z['groups']*2+z['x'][:,53].astype(int);unique,first,inv=np.unique(cells,return_index=True,return_inverse=True);x=z['x'][first,39:53].astype(float);np.testing.assert_array_equal(x[inv],z['x'][:,39:53]);n=np.bincount(inv,weights=z['w']);y=np.bincount(inv,weights=z['w']*z['y']);return dict(context=x,source=unique%2,groups=unique//2,n=n,y=y)

def fit_prior(a,keep,kind,reg):
    mean=np.average(a['context'][keep],axis=0,weights=a['n'][keep]);std=np.sqrt(np.average((a['context'][keep]-mean)**2,axis=0,weights=a['n'][keep])).clip(1e-5);x=design(a['context'][keep],a['source'][keep],mean,std,kind);n=a['n'][keep];y=a['y'][keep];total=n.sum();pen=np.ones(x.shape[1]);pen[:2]=0
    def fun(b):
        v=x@b;f=(n*np.logaddexp(0,v)-y*v).sum()/total+.5*reg*np.dot(pen*b,b);g=x.T@(n*expit(v)-y)/total+reg*pen*b;return f,g
    initial=np.zeros(x.shape[1])
    for s in [0,1]:
        hit=y[a['source'][keep]==s].sum()/n[a['source'][keep]==s].sum();initial[s]=np.log(hit/(1-hit))
    sol=minimize(fun,initial,jac=True,method='L-BFGS-B',options={'gtol':1e-9,'ftol':1e-14,'maxiter':1000});assert sol.success,sol.message;assert np.max(np.abs(sol.jac))<1e-6
    return dict(coef=sol.x,mean=mean,std=std,kind=kind,reg=reg,max_gradient=float(abs(sol.jac).max()))

def predict(m,context,source):return expit(design(context,source,m['mean'],m['std'],m['kind'])@m['coef'])

def context_logits(model, features, state, strength=20.):
    prior=predict(state,features[:,39:53],features[:,53].astype(int));values=[]
    for tree in model.estimators_:
        leaves=tree.apply(features);n=tree.tree_.weighted_n_node_samples[leaves];prob=tree.predict_proba(features)[:,1]
        values.append((n*prob+strength*prior)/(n+strength))
    p=np.mean(values,0).clip(1e-12,1-1e-12)
    return np.log(p)-np.log1p(-p),prior

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert os.getenv('SLURM_JOB_ID');c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=False)
    parents={name:audited_parent(c[name],d) for name in ['calibration_parent','forest_parent','anchor_parent','old_insertion_parent','score_parent']}
    parent,pm,pa=parents['score_parent'];selection=json.loads(Path(c['selection_result']).read_text())
    assert selection['status']=='passed' and selection['new_best'] and selection['ndcg20']==c['reference_ndcg20']
    assert c['strength']==20.;inputs={str(a.config.resolve()):sha256(a.config),str(Path(c['reference']).resolve()):sha256(c['reference']),str(Path(c['selection_result']).resolve()):sha256(c['selection_result'])};checks=[];rankers=list(pm['rankers'])
    def verified(name,relative):
        root,manifest,audit=parents[name];path=root/relative;assert sha256(path)==audit['artifacts'][str(path.resolve())],path;inputs[str(path.resolve())]=sha256(path);return path
    for stage in ['validation','full']:
        folder=out/stage;folder.mkdir();cachepath=verified('calibration_parent',stage+'/calibration.npz');z=dict(np.load(cachepath));assert z['groups'].max()+1==(3050 if stage=='validation' else 3660)
        checkpoint=verified('forest_parent',stage+'/calibrator.pkl');model=pickle.loads(checkpoint.read_bytes());aggregate_data=aggregate(z);state=fit_prior(aggregate_data,np.ones(len(aggregate_data['groups']),bool),c['prior_kind'],c['regularization']);priorpath=folder/'context_prior.pkl';priorpath.write_bytes(pickle.dumps(state));restored=pickle.loads(priorpath.read_bytes())
        logits,prior=context_logits(model,z['outer_x'],state,c['strength']);replay,replay_prior=context_logits(pickle.loads(checkpoint.read_bytes()),z['outer_x'],restored,c['strength']);np.testing.assert_array_equal(logits,replay);np.testing.assert_array_equal(prior,replay_prior);priors=np.array([prior[z['outer_x'][:,53]==g].mean() for g in [0,1]])
        refpath=verified('score_parent','scores.npy' if stage=='full' else 'validation/predictions.npz');anchorpath=verified('anchor_parent','scores.npy' if stage=='full' else 'validation/predictions.npz');oldpath=verified('old_insertion_parent','scores.npy' if stage=='full' else 'validation/predictions.npz')
        reference=np.load(refpath) if stage=='full' else np.load(refpath)['scores'];anchor=np.load(anchorpath) if stage=='full' else np.load(anchorpath)['scores'];old=np.load(oldpath) if stage=='full' else np.load(oldpath)['scores'];control,_=insert(forest_logits(model,z['outer_x']),z['outer_users'],z['outer_items'],z['outer_old'],anchor);np.testing.assert_array_equal(control,old)
        changed,added=insert(logits,z['outer_users'],z['outer_items'],z['outer_old'],anchor);score=reference.astype(np.float64)+(changed.astype(np.float64)-old.astype(np.float64));np.testing.assert_array_equal(score[~added],reference[~added]);fit=np.arange(len(d.users)) if stage=='full' else d.train_rows;seen=d.matrix(fit,dtype=bool);eligible=~seen&seen.any(0)[None];assert eligible[added].all();ranks=topk(score,seen,seen.any(0));np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.savez_compressed(folder/'predictions.npz',scores=score,rankings=ranks,logits=logits,priors=prior)
        if stage=='validation':
            expected=np.load(c['reference']);np.testing.assert_array_equal(logits,expected['logits']);np.testing.assert_array_equal(score,expected['scores']);np.testing.assert_array_equal(ranks,expected['rankings']);metric,per=ranking_metrics(ranks,d.targets());ndcg=metric['ndcg@20'];assert ndcg==c['reference_ndcg20'];discount=1/np.log2(np.arange(2,22));manual=np.array([sum(discount[j] for j,item in enumerate(ranks[u]) if item in set(t))/discount[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())]);np.testing.assert_allclose(manual,expected['ndcg'],atol=1e-14,rtol=0)
            np.testing.assert_array_equal(prior,expected['priors']);dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,priors_logits_scores_ranks_exact=True,context_binomial_fit_stationary=True,independent_fullsort_scalar_dcg=True,nonadded_exact=True,source_kind=c['prior_kind']))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,seen)
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[ranks[u]].tolist()
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,mean_refit_context_priors=priors.tolist(),context_prior_gradient=state['max_gradient'],frozen_audited_full_models_reused=True,csv=csvcheck,no_old_holdout_evaluation=True,nonadded_exact=True))
        rankers.append(dict(checkpoint=str(priorpath.resolve()),checkpoint_sha256=sha256(priorpath)));checks.append(dict(stage=stage,priors=priors.tolist(),old_jeffreys_exact=True,checkpoint_exact=True,nonadded_exact=True));print('REPLAY',stage,priors.tolist(),flush=True);del z,model,score;gc.collect()
    dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];stages=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=stages,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=ndcg,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);dump(out/'independent_replay_audit.json',dict(status='passed',checks=checks,artifacts={str(path.resolve()):sha256(path) for path in out.rglob('*') if path.is_file()},exact_selected_validation_replay=True,audited_full_data_caches=True,independent_fullsort_and_dcg=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
