"""Exactly reproduce the selected rare-VAE mixture and refit its new heads."""
import argparse,csv,gc,json,os,subprocess
from pathlib import Path
from datetime import datetime,timezone
import joblib
import numpy as np
import torch
from .data import load_data,sha256
from .io_utils import dump
from .personal_rating_refit import source_hashes
from .submission_bases import full_context
from .rerank import context
from .ensemble import transform
from .future_rare_refit import fixed_scores
from .served_population_refit import parent_state
from .served_population import predict
from .positive_focus_refit import load_inputs,teacher_for,linear_component
from .rare_vae_focus import KINDS,MODES,Residual,fit,confidence
from .rare_vae_features import augment
from .mixture_quality_refit import seal_parent,treecheck
from .disagreement_quality import weight
from .evaluation import topk,ranking_metrics,write_submission


# Parent manifests share many immutable ancestors. Hash each unchanged file once
# per process; size/mtime/ctime changes invalidate the cache.
_file_sha256=sha256
_hash_cache={}
def sha256(path):
    p=Path(path).resolve();st=p.stat();key=(str(p),st.st_size,st.st_mtime_ns,st.st_ctime_ns)
    if key not in _hash_cache:_hash_cache[key]=_file_sha256(p)
    return _hash_cache[key]
from . import mixture_quality_refit as _parents, positive_focus_refit as _focus
_parents.sha256=sha256
_focus.sha256=sha256


def final_mixture(c,d,new,full):
    seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool);eligible=~seen&seen.any(0)[None]
    used=[]
    def get(p,key='scores'):
        p=Path(p);used.append(p)
        return np.load(p) if p.suffix=='.npy' else np.load(p)[key]
    if full:
        ce=get(Path(c['ce_full'])/'scores.npy');focus=get(Path(c['focus_full'])/'scores.npy')
        w=get(Path(c['gate_full'])/'full/weights.npy');gate=get(Path(c['gate_full'])/'scores.npy')
        tailfile=Path(c['tail_full'])/'full/predictions.npz';tail=get(Path(c['tail_full'])/'scores.npy')
        gp=Path(c['gate_full'])/'full/gate.joblib';xp=Path(c['gate_full'])/'full/features_targets.npz';used.extend([gp,xp])
        state=joblib.load(gp)
        with np.load(xp) as z:np.testing.assert_array_equal(w,weight(state,z['outer_context']));treecheck(state['model'],z['outer_context'])
    else:
        ce=get('report/round156/warmup_lookahead/predictions.npz');focus=get('report/round206/full/ce_easy20/predictions.npz')
        gp='report/round264/gates/disagreement_tree/predictions.npz';w=get(gp,'focus_weight');gate=get(gp)
        tailfile=Path('report/round278/abs_tail_recalibration/predictions.npz');tail=get(tailfile)
    delta=.1*(transform(get(tailfile,'head'),eligible,'rrf')-transform(get(tailfile,'basehead'),eligible,'rrf'))
    # Match the established gate's cast before score arithmetic.
    w=w.astype(ce.dtype)
    old=(1-w[:,None])*ce+w[:,None]*focus
    np.testing.assert_array_equal(old,gate);np.testing.assert_array_equal(old+delta,tail)
    return (1-w[:,None])*ce+w[:,None]*new+delta,used


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--stage',choices=['all','validation','full'],default='all');ap.add_argument('--reuse-trained',action='store_true')
    a=ap.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert 'TITAN' in torch.cuda.get_device_name().upper();torch.use_deterministic_algorithms(False)
    assert not a.reuse_trained or a.stage=='full'
    c=json.loads(a.config.read_text());out=a.out;assert not (out/'manifest.json').exists();d=load_data('../data');source=Path(__file__).resolve().parents[1]
    selected=json.loads(Path(c['reference']).with_name('audit.json').read_text());assert selected['status']=='passed' and selected['ndcg20']==c['selected_validation_ndcg20'] and sha256(c['reference'])==selected['predictions_sha256']
    focus=Path(c['focus_reference']);audit=json.loads((focus/'audit.json').read_text());assert audit['status']=='passed'
    sealed={str(Path(p).resolve()):h for p,h in audit['artifacts'].items()};allpaths=[];rankers=[];sources=[]
    for key in ['parent_reference_full','tail_full']:
        pm,sp,srcs=seal_parent(c[key],d);sealed.update(sp);rankers.extend(pm['rankers']);sources.extend(srcs)
    for filename in (['teacher_extraction.json'] if a.stage=='validation' else ['teacher_extraction.json','teacher_full_audit.json']):
        ta=json.loads((out/filename).read_text());assert ta['status']=='passed' and ta['data_hashes']==d.hashes;sealed.update(ta['artifacts']);rankers.extend(ta['rankers'])
    for path,h in sealed.items():assert sha256(path)==h,path
    inputs=[a.config,Path(c['reference']),Path(c['reference']).with_name('audit.json'),focus/'audit.json',out/'teacher_extraction.json'];prior=Path(c['parent_reference_full'])
    if a.stage!='validation':inputs.append(out/'teacher_full_audit.json')
    if a.stage=='full':
        v=json.loads((out/'extraction_audit.json').read_text());assert v['status']=='passed';metric=v['ndcg20']
        replay,_=final_mixture(c,d,np.load(out/'validation/focus_scores.npy'),False)
        np.testing.assert_array_equal(replay,np.load(c['reference'])['scores'])
        previous=json.loads((out/'validation_provenance.json').read_text());sealed.update(previous['artifacts']);rankers.extend(previous['rankers'])
        for path,h in previous['artifacts'].items():assert sha256(path)==h,path
    for full in ([False] if a.stage=='validation' else [True] if a.stage=='full' else [False,True]):
        stage=out/('full' if full else 'validation');stage.mkdir(exist_ok=a.reuse_trained);q,qp=load_inputs(c,full);inputs.append(qp)
        ctx=full_context(d) if full else context(d,d.train_rows,d.valid_rows);eligible=~ctx.seen&ctx.active[None]
        fixed,used=fixed_scores(c,q,ctx,full);inputs.extend(used);allpaths.extend(used)
        reference=np.load(prior/'scores.npy') if full else np.load(c['reference_parent'])['scores'];inputs.append(prior/'scores.npy' if full else Path(c['reference_parent']))
        teachers={}
        for seed in c['seeds']:
            teacher,paths,proof=teacher_for(c,q,full,seed);teachers[seed]=(teacher,proof);inputs.extend(paths);allpaths.extend(paths)
            if not full:np.testing.assert_array_equal(teacher.cpu().numpy(),np.load(f'report/round77/oof_binary/teacher_seed{seed}.npy'))
        precision=confidence(torch.stack([teachers[s][0] for s in c['seeds']]),q['mask'])
        fp,paths=augment(q,c,out,full);inputs.extend(paths);dump(stage/'feature_normalization.json',fp);finals=[];checks=[]
        for kind in KINDS:
            folder=stage/kind;folder.mkdir(exist_ok=a.reuse_trained);bag=[]
            for seed in c['seeds']:
                teacher,proof=teachers[seed];parent,pp=parent_state(c,full,seed);inputs.append(pp);allpaths.append(pp)
                path=folder/f'seed{seed}.pt'
                if a.reuse_trained:
                    ck=torch.load(path,map_location='cuda',weights_only=True);assert ck['mode']==MODES[kind] and ck['seed']==seed and ck['teacher_proof']==proof
                    m=Residual(d.shape[0],MODES[kind],parent).cuda();m.load_state_dict(ck['state']);m.balance_trace=ck['balance_trace'];m.balance_initial=ck['initial_losses'];m.lookahead_trace=ck['lookahead_trace'];loss=None
                    for k,v in m.parent.state_dict().items():torch.testing.assert_close(v,parent[k].to(v.device),atol=0,rtol=0)
                else:m,loss=fit(q,teacher,parent,kind,seed,precision,c['epochs'])
                s=predict(m,q)
                state={k:v.detach().cpu() for k,v in m.state_dict().items()};path=folder/f'seed{seed}.pt'
                if not a.reuse_trained:torch.save(dict(state=state,mode=MODES[kind],seed=seed,teacher_proof=proof,balance_trace=m.balance_trace,initial_losses=m.balance_initial,lookahead_trace=m.lookahead_trace),path)
                allpaths.append(path)
                if not full:
                    op=focus/kind/f'seed{seed}.pt';tp=focus/kind/f'seed{seed}_trajectory.pt';inputs.extend([op,tp]);old=torch.load(op,map_location='cpu',weights_only=True)['state'];trace=torch.load(tp,map_location='cpu',weights_only=True)
                    assert trace['names']==m.lookahead_trace['names']
                    for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
                    for k in ['trajectory','before_sync','gradients','slow']:torch.testing.assert_close(m.lookahead_trace[k],trace[k],atol=0,rtol=0)
                replay=Residual(d.shape[0],MODES[kind],parent).cuda();replay.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state']);np.testing.assert_array_equal(s,predict(replay,q))
                bag.append(s);checks.append(dict(kind=kind,seed=seed,loss=loss,parent_frozen=True,checkpoint_exact=True,validation_weights_trajectory_gradients_exact=not full));print('FIT',full,kind,seed,loss,flush=True)
                del m,replay,parent;gc.collect();torch.cuda.empty_cache()
            head=np.mean(bag,0)
            if a.reuse_trained:np.testing.assert_array_equal(head,np.load(folder/'head.npy'))
            else:np.save(folder/'head.npy',head)
            score=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed;finals.append(score)
            if not full:
                with np.load(focus/kind/'predictions.npz') as z:np.testing.assert_array_equal(head,z['head']);np.testing.assert_array_equal(score,z['scores'])
        score=.5*reference+.5*np.mean(finals,0);component,paths=linear_component(c,d,full);inputs.extend(paths)
        score=.95*score+.05*transform(component,eligible,'rrf')
        if a.reuse_trained:np.testing.assert_array_equal(score,np.load(stage/'focus_scores.npy'))
        else:np.save(stage/'focus_scores.npy',score)
        if not full:np.testing.assert_array_equal(score,np.load(focus/'predictions.npz')['scores'])
        score,paths=final_mixture(c,d,score,full);inputs.extend(paths);ranks=topk(score,ctx.seen,ctx.active)
        np.testing.assert_array_equal(ranks,np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')[:,:20]);np.save(stage/'scores.npy',score)
        if not full:
            with np.load(c['reference']) as z:np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(ranks,z['rankings']);pv=z['ndcg']
            metric=ranking_metrics(ranks,d.targets())[0]['ndcg@20'];assert abs(metric-c['selected_validation_ndcg20'])<1e-14
            disc=1/np.log2(np.arange(2,22));manual=[sum(disc[j] for j,i in enumerate(ranks[u]) if i in set(t))/disc[:min(20,len(set(t)))].sum() for u,t in enumerate(d.targets())];np.testing.assert_allclose(manual,pv,atol=1e-14,rtol=0)
            dump(out/'extraction_audit.json',dict(status='passed',ndcg20=metric,all12_weights_trajectories_gradients_and_scores_exact=True,independent_fullsort_and_dcg=True,checks=checks))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,ctx.seen)
            with (out/'recommendations.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==588
            for row,u,ident in zip(rows,d.test_users,d.test_ids):assert int(row['id'])==ident and list(map(int,row['recommendations'].split()))==d.item_ids[ranks[u]].tolist()
            oldr=topk(np.load(Path(c['tail_full'])/'scores.npy'),ctx.seen,ctx.active)
            dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,checks=checks,csv=csvcheck,validation_ndcg20=None,changed_test_users=int((ranks[d.test_users]!=oldr[d.test_users]).any(1).sum()),independent_id_order_verified=True,gate_checkpoint_replay=True,old_control_exact=True))
        del q,teachers,teacher,finals,fixed,reference,score,bag;gc.collect();torch.cuda.empty_cache()
    allpaths.extend(Path(c['linear_full'])/stage/'model.pt' for stage in ['validation','full'])
    sealed.update({str(p.resolve()):sha256(p) for p in set(inputs)});dump(out/'input_hashes.json',sealed)
    rankers.extend(dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in set(allpaths));rankers=list({r['checkpoint']:r for r in rankers}.values())
    sources=list({s['source_root']:s for s in sources}.values())
    if a.stage=='validation':
        sealed.update({str(p.resolve()):sha256(p) for p in (out/'validation').rglob('*') if p.is_file()});sealed[str((out/'extraction_audit.json').resolve())]=sha256(out/'extraction_audit.json')
        dump(out/'validation_provenance.json',dict(status='passed',artifacts=sealed,rankers=rankers));print('VALIDATION_COMPLETE',metric,flush=True);return
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=sources,rankers=rankers,data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=metric,validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);artifacts={str(p.resolve()):sha256(p) for p in out.rglob('*') if p.is_file()}
    dump(out/'independent_replay_audit.json',dict(status='passed',artifacts=artifacts,exact_validation_retraining=True,full_checkpoints_exact=True,independent_features_fullsort_dcg_and_ids=True,no_fullfit_holdout_evaluation=True))
    dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],peak_gpu_bytes=torch.cuda.max_memory_allocated()));print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
