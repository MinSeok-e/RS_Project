"""Replay audited heads, refit the selected quality gate, and export one CSV."""
import argparse,csv,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,torch,sklearn
from .data import load_data,sha256
from .evaluation import topk,ranking_metrics,write_submission
from .personal_rating_refit import source_hashes
from .io_utils import dump
from .context_quality_gate import rrf,quality,combine
from .disagreement_quality import features,fit_gate,weight
from .cdf_rating import KINDS,MODES,Residual
from .served_population import predict as head_predict

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=True);assert not (out/'manifest.json').exists();d=load_data('../data');qp=Path(c['quality_parent']);pm=json.loads((qp/'manifest.json').read_text());pa=json.loads((qp/'independent_replay_audit.json').read_text());assert pm['status']=='complete' and pm['fit_interactions']==80621 and pm['data_hashes']==d.hashes and pa['status']=='passed'
    sealed={**json.loads((qp/'input_hashes.json').read_text()),**pa['artifacts']};sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256']),*pm['stage_sources']]
    for source in sources:sealed.update({str(Path(source['source_root'])/k):v for k,v in source['source_sha256'].items()})
    for r in pm['rankers']:sealed[r['checkpoint']]=r['checkpoint_sha256']
    for path,h in sealed.items():assert sha256(path)==h,path
    inputs={**sealed,str(a.config.resolve()):sha256(a.config),str((qp/'manifest.json').resolve()):sha256(qp/'manifest.json')};artifacts={};newrankers=[];weights={};allchecks=[]
    for full in [False,True]:
        stage='full' if full else 'validation';folder=out/stage;folder.mkdir(exist_ok=False);path=Path(c['prepared_parent'])/'full/head_inputs.pt' if full else Path('report/round44/prepared.pt');q=torch.load(path,map_location='cpu',weights_only=False);inputs[str(path.resolve())]=sha256(path)
        mask=q['mask'].numpy();om=q['outer_mask'].numpy();truth=q['truth'].numpy();users=q['users'].numpy();nfolds=6 if full else 5;assert len(users)==610*nfolds
        if full:
            ideal=np.cumsum(1/np.log2(np.arange(2,22))).astype(np.float32);ids=np.argmin(np.abs(q['idcg'].numpy()[:,None]-ideal[None]),1);np.testing.assert_array_equal(q['idcg'].numpy(),ideal[ids]);counts=ids+1
        else:counts=q['true_counts'].numpy()
        seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool);opop=np.zeros(om.shape,np.float32);opop[om]=seen.sum(0)[q['outer_items']]
        if not full:np.testing.assert_array_equal(opop,q['outer_pop'].numpy())
        ranks=[];outer=[];qualities=[];checks=[]
        oq={k:q[k] for k in ['outer','outer_mask','outer_context','outer_users','outer_items','shape']}
        for k in ['outer','outer_mask','outer_context']:oq[k]=oq[k].cuda()
        for obj,parent in zip(['ce','focus'],c['head_parents']):
            rr=np.zeros((*mask.shape,3));assigned=np.zeros(len(mask),int)
            for f in range(nfolds):
                source=qp/stage/'oof'/f'{f}_{obj}';meta=json.loads((source/'results.json').read_text());path=source/'held_predictions.npz';assert meta['status']=='passed' and meta['held_fit_weights_zero'] and sha256(path)==meta['prediction_sha256']
                for ck in meta['checks']:assert sha256(ck['path'])==ck['sha256']
                with np.load(path) as z:
                    ix=z['indices'];np.testing.assert_array_equal(q['fold_index'][ix],f);assigned[ix]+=1
                    for j,b in enumerate(KINDS):rr[ix,:,j]=rrf(z[b],mask[ix])
                inputs[str(path.resolve())]=sha256(path)
            assert (assigned==1).all();ranks.append(rr);qualities.append(quality(rr.mean(2),truth,mask,counts));oo=np.zeros((*om.shape,3))
            for j,b in enumerate(KINDS):
                bag=[]
                for seed in c['seeds']:
                    path=Path(parent)/stage/b/f'seed{seed}.pt';name=str(path.resolve());assert name in sealed and sha256(path)==sealed[name];state=torch.load(path,map_location='cuda',weights_only=True)['state'];parent_state={k[len('parent.'):]:v for k,v in state.items() if k.startswith('parent.')};m=Residual(d.shape[0],MODES[b],parent_state).cuda();m.load_state_dict(state);bag.append(head_predict(m,oq));del m,state,parent_state;gc.collect();torch.cuda.empty_cache()
                head=np.mean(bag,0);path=Path(parent)/stage/b/'head.npy';np.testing.assert_array_equal(head,np.load(path));inputs[str(path.resolve())]=sha256(path);raw=np.zeros(om.shape);raw[om]=head[q['outer_users'],q['outer_items']];oo[:,:,j]=rrf(raw,om);checks.append(dict(stage=stage,objective=obj,branch=b,all4checkpoint_heads_exact=True))
            outer.append(oo)
        del oq;gc.collect();torch.cuda.empty_cache();x=np.column_stack([q['context'].numpy().astype(float),features(ranks,mask,q['pop'].numpy())]);ox=np.column_stack([q['outer_context'].numpy().astype(float),features(outer,om,opop)]);y=qualities[1]-qualities[0]
        with np.load(qp/stage/'gate/0/targets.npz') as old:np.testing.assert_array_equal(y,old['delta']);np.testing.assert_array_equal(users,old['users'])
        if not full:
            with np.load(c['validation_features']) as old:np.testing.assert_array_equal(x,old['context']);np.testing.assert_array_equal(ox,old['outer_context']);np.testing.assert_array_equal(y,old['target'])
        state,cv=fit_gate(x,y,users,d.shape[0]);w=weight(state,ox);path=folder/'gate.joblib';joblib.dump(state,path);replayed=joblib.load(path);np.testing.assert_array_equal(w,weight(replayed,ox));refit,rcv=fit_gate(x,y,users,d.shape[0]);assert cv==rcv;np.testing.assert_array_equal(w,weight(refit,ox))
        if not full:assert cv==json.loads(Path(c['validation_selection']).read_text())['selections']['disagreement_tree']['cv']
        np.savez_compressed(folder/'features_targets.npz',context=x,outer_context=ox,target=y,users=users);np.save(folder/'weights.npy',w);weights[stage]=w;newrankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)));allchecks.extend(checks)
        dump(folder/'gate_audit.json',dict(status='passed',cv=cv,selected=min(cv,key=lambda row:row['mse']),fit_queries=len(x),independent_refit_exact=True,checkpoint_weight_exact=True,outer_labels_used=False,quality_targets_exact=True,raw_head_replay=checks,weight_min=float(w.min()),weight_max=float(w.max()),weight_mean=float(w.mean())))
        del q,ranks,outer,rr,x,ox,truth,refit,state;gc.collect()
    vals=[]
    for path in c['validation_parents']:
        with np.load(path) as z:vals.append(z['scores'].copy())
        inputs[str(Path(path).resolve())]=sha256(path)
    s=combine(*vals,weights['validation']);seen=d.matrix(d.train_rows,dtype=bool);rr=topk(s,seen,seen.any(0));metric=ranking_metrics(rr,d.targets())[0]['ndcg@20'];assert abs(metric-c['selected_validation_ndcg20'])<1e-12
    with np.load(c['validation_reference']) as z:np.testing.assert_array_equal(s,z['scores']);np.testing.assert_array_equal(rr,z['rankings']);pv=z['ndcg'].copy()
    discount=1/np.log2(np.arange(2,22));manual=[sum(discount[j] for j,i in enumerate(rr[u]) if i in set(t))/discount[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())];np.testing.assert_allclose(manual,pv,atol=1e-14,rtol=0);np.savez_compressed(out/'validation.npz',scores=s,rankings=rr,ndcg=pv);dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric,features_targets_cv_weights_scores_ranks_exact=True,independent_dcg=True))
    vals=[];seen=d.matrix(np.arange(len(d.users)),dtype=bool)
    for path in c['head_parents']:
        path=Path(path);m=json.loads((path/'manifest.json').read_text());assert m['status']=='complete' and m['data_hashes']==d.hashes and m['fit_interactions']==80621;assert sha256(path/'scores.npy')==m['root_scores_sha256'];vals.append(np.load(path/'scores.npy'));inputs[str((path/'scores.npy').resolve())]=sha256(path/'scores.npy')
    s=combine(*vals,weights['full']);rr=topk(s,seen,seen.any(0));np.save(out/'scores.npy',s);check=write_submission(out/'recommendations.csv',d,rr,seen);expected=np.argsort(-np.where(~seen&seen.any(0)[None],s,-np.inf),axis=1,kind='stable')[:,:20];np.testing.assert_array_equal(rr,expected)
    with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==588
    for row,user,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[rr[user]].tolist()
    for key in ['validation_reference','validation_features','validation_selection']:inputs[str(Path(c[key]).resolve())]=sha256(c[key])
    dump(out/'input_hashes.json',inputs);source=Path(__file__).resolve().parents[1];rankers=pm['rankers']+newrankers
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=sources,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,sklearn_version=sklearn.__version__,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=check)})
    dump(out/'manifest.json',manifest);dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,checks=check,full_gate_refit=True,raw_head_replay=allchecks,validation_ndcg20=None))
    artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()};dump(out/'independent_replay_audit.json',dict(status='passed',artifacts=artifacts,all48rawheads_replayed=True,all_parent_hashes_verified=True,gate_independent_refit=True,independent_fullsort_id_mapping=True,no_fullfit_holdout_evaluation=True));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,check,flush=True)

if __name__=='__main__':main()
