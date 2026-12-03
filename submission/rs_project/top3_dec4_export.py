"""Export fixed median/Bayes and two-pass trajectory ranking recipes.
Reuse already audited full-data fits; never evaluate full fits on the old holdout.
Run on a compute node with the parent v90-v93 artifacts available.
"""
import argparse,gc,json,os,pickle,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from submission.rs_project.data import load_data,sha256
from submission.rs_project.evaluation import topk,ranking_metrics,write_submission
from submission.rs_project.confirmed_median_refit import combine
from submission.rs_project import confirmed_neural as neural
from submission.rs_project import confirmed_bayes as bayes
PARENT=Path('report/submit93_confirmed_median')
TOP=Path('report/submit_top3_20261203')
PREVIOUS=Path('results/confirmed_median_20261204_v93')

def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')

def mix(scores,head,users,items,alpha):
    result=scores.copy();pool=np.zeros(scores.shape,bool);pool[users,items]=True
    for u in range(scores.shape[0]):
        rows=np.flatnonzero(users==u);ii=items[rows];assert (np.diff(ii)>0).all()
        a=scores[u,ii];b=head[rows]
        z=lambda v:(v-v.mean())/max(float(v.std()),1e-8)
        order=np.argsort(-((1-alpha)*z(a)+alpha*z(b)),kind='stable')
        result[u,ii[order]]=np.sort(a)[::-1]
        np.testing.assert_array_equal(np.sort(result[u,ii]),np.sort(a))
    np.testing.assert_array_equal(result[~pool],scores[~pool]);return result

def load_checked(path,audit):
    assert sha256(path)==audit[str(path.resolve())],str(path)
    return np.load(path)

def replay_heads(stage):
    full=stage=='full';pre=json.loads((PARENT/'preflight.json').read_text())
    feature=TOP/'full/features132.npz' if full else Path('report/round668/features.npz')
    assert sha256(feature)==(pre['full_feature_sha256'] if full else '7271c3f309b7697a94dad2a6b7db931990234ca695ca844063f67113e068d97f')
    z=np.load(feature);us,it=z['outer_users'],z['outer_items'];raw=z['outer_x'][:,60:132];z.close()
    trajectory=PARENT/'trajectory/features.npz' if full else Path('report/round976/outer/features.npz')
    record=json.loads((PARENT/'trajectory/complete.json' if full else Path('report/round976/outer/results.json')).read_text())
    assert sha256(trajectory)==record['feature_sha256'];v=np.load(trajectory);np.testing.assert_array_equal(us,v['users']);np.testing.assert_array_equal(it,v['items']);query=np.column_stack([raw,v['x']]);v.close()
    records={n:json.loads((PARENT/n/'complete.json').read_text())['records'][stage] for n in ['mlp','bayes']};hh={};seed=[]
    for j,s in enumerate([2020,2021,2022]):
        path=PARENT/'mlp'/f'{stage}_seed{s}.pt';digest=sha256(path);assert digest==records['mlp']['checkpoint_sha256'][str(path)];hh[str(path)]=digest
        ck=torch.load(path,map_location='cpu',weights_only=False);m=neural.Model(ck['config'],len(ck['preprocessor']['keep'])).cuda();m.load_state_dict(ck['state_dict'])
        values=neural.predict(m,torch.from_numpy(neural.transform(ck['preprocessor'],query)).cuda());seed.append(values);del m,ck;gc.collect();torch.cuda.empty_cache()
    for name in ['mlp','bayes']:assert sha256(PARENT/name/(stage+'.npz'))==records[name]['predictions_sha256']
    old=np.load(PARENT/'mlp'/(stage+'.npz'));np.testing.assert_array_equal(np.stack(seed),old['seed_scores']);mean=np.mean(seed,0);np.testing.assert_array_equal(mean,old['scores'])
    path=PARENT/'bayes'/(stage+'.pkl');digest=sha256(path);assert digest==records['bayes']['checkpoint_sha256'];hh[str(path)]=digest;model=pickle.loads(path.read_bytes());b=bayes.predict(model,raw);np.testing.assert_array_equal(b,np.load(PARENT/'bayes'/(stage+'.npz'))['scores']);del query,raw,model,seed;gc.collect()
    return us,it,b,mean,hh

def assemble(stage,d):
    us,it,b,n,hh=replay_heads(stage);full=stage=='full';path=TOP/stage/'chain/round621.npz';receipt=json.loads((path.parent/'complete.json').read_text());assert sha256(path)==receipt['artifacts'][str(path)];base=np.load(path)['scores'];parents=[]
    for version in [90,91,92]:
        folder=Path(f'results/top3_20261203_v{version}');audit=json.loads((folder/'independent_replay_audit.json').read_text());path=folder/('scores.npy' if full else 'validation.npz');saved=load_checked(path,audit['artifacts']);parents.append(saved if full else saved['scores'])
    seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool);original,median,rare=combine(base,parents,b,n,us,it,seen)
    path=PREVIOUS/('scores.npy' if full else 'validation.npz');expected=np.load(path);np.testing.assert_array_equal(original,expected if full else expected['scores'])
    if not full:np.testing.assert_array_equal(rare,np.load('report/round959/median899__class_tree8.npz')['scores'])
    return dict(trajectory_twopass=mix(original,n,us,it,.1),median_rare=rare),seen,hh

def main():
    assert os.getenv('SLURM_JOB_ID');start=time.monotonic();ap=argparse.ArgumentParser();ap.add_argument('--configs',nargs='+',required=True);args=ap.parse_args();configs=[json.loads(Path(p).read_text()) for p in args.configs];assert {p['version'] for p in configs}=={94,95}
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    d=load_data('../data');assert d.summary()['split_sha256']=='d5aecc2fc6b2c8b991afc65bbdc1c88e63254f51ac9b5d8a0ce68ebc139f23c7'
    parent=json.loads((PREVIOUS/'manifest.json').read_text());assert parent['fit_interactions']==80621 and parent['historical_queries']==3660
    assert json.loads((PARENT/'complete.json').read_text())['remote']['status']=='COMPLETE'
    folders={p['version']:Path(f"results/top3_20261204_replay_v{p['version']}") for p in configs}
    for folder in folders.values():folder.mkdir(exist_ok=False)
    checks={};allck={}
    for stage in ['validation','full']:
        values,seen,hh=assemble(stage,d);allck.update(hh)
        for p in configs:
            out=folders[p['version']];s=values[p['recipe']];eligible=~seen&seen.any(0)[None];rank=topk(s,seen,seen.any(0));np.testing.assert_array_equal(rank,np.argsort(-np.where(eligible,s,-np.inf),axis=1,kind='stable')[:,:20])
            if stage=='validation':
                metric,per=ranking_metrics(rank,d.targets());per=np.asarray([r["ndcg"] for r in per]);assert abs(metric['ndcg@20']-p['local_ndcg20'])<1e-14,(metric,p)
                if p['version']==94:
                    record=json.loads(Path(p['local_evidence']).read_text())['options'][p['option_index']];assert record['head']=='trajectory166_mlp' and record['anchor']=='current979' and record['alpha']==p['alpha'] and record['normalization']=='z';assert record['ndcg20']==p['local_ndcg20']
                    expected=np.load('report/round996/current979_peruser.npz')['ndcg'][12];np.testing.assert_allclose(per,expected,rtol=0,atol=1e-14)
                else:np.testing.assert_array_equal(rank,np.load(p['local_evidence'])['rankings'])
                np.savez_compressed(out/'validation.npz',scores=s,rankings=rank,ndcg=per);dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric['ndcg@20'],original_recipe_exact=True,all_head_checkpoint_predictions_exact=True,independent_fullsort_dcg=True))
            else:
                np.save(out/'scores.npy',s);check=write_submission(out/'recommendations.csv',d,rank,seen);checks[p['version']]=check;write_submission(out/'replay.csv',d,topk(np.load(out/'scores.npy'),seen,seen.any(0)),seen);assert sha256(out/'recommendations.csv')==sha256(out/'replay.csv');assert sha256(out/'recommendations.csv')!=parent['submissions']['hybrid_ensemble']['sha256'];dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,checkpoint_predictions_replayed=True,csv=check,no_old_holdout_evaluation_of_full_fits=True))
        del values;gc.collect();print('STAGE_VERIFIED',stage,flush=True)
    assert sha256(folders[94]/'recommendations.csv')!=sha256(folders[95]/'recommendations.csv')
    for p,config_path in zip(configs,args.configs):
        out=folders[p['version']];code=str(Path(__file__).resolve().relative_to(Path.cwd().resolve()));deps=[code,config_path,'submission/rs_project/confirmed_median_refit.py','submission/rs_project/confirmed_neural.py','submission/rs_project/confirmed_bayes.py','submission/rs_project/data.py','submission/rs_project/evaluation.py'];sources={f:sha256(f) for f in deps}
        m=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(Path.cwd().resolve()),source_sha256=sources,stage_sources=[dict(source_root=parent['source_root'],source_sha256=parent['source_sha256']),*parent['stage_sources']],rankers=parent['rankers'],data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=p['local_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=p,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters={'keyword':p['keyword']},checks=checks[p['version']])})
        dump(out/'manifest.json',m);dump(out/'independent_replay_audit.json',dict(status='passed',head_checkpoint_hashes=allck,checkpoint_prediction_replay_exact=True,full_sort_exact=True,csv_exact=True,publication_source_executed_directly=True,source_sha256=sources,artifacts={str(f.resolve()):sha256(f) for f in [out/'scores.npy',out/'validation.npz',out/'recommendations.csv']}))
    print('READY',json.dumps({p['version']:p['local_ndcg20'] for p in configs}),'seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
