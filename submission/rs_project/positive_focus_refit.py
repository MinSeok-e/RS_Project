"""Exactly reproduce the selected residual consensus, refit, and export."""
import argparse,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .io_utils import dump
from .personal_rating_refit import source_hashes
from .submission_bases import full_context
from .rerank import context
from .ensemble import transform
from .mapped_linear import MappedLinear
from .future_rare_refit import fixed_scores
from .served_population_refit import parent_state
from .served_population import predict
from .positive_focus import KINDS,MODES,Residual,fit,confidence
from .evaluation import topk,ranking_metrics,write_submission
def search_dir(kind):return Path("report/round206/full/ce_easy20")/kind
def linear_component(c,d,full):
    from .lrec_square import predict as linear_predict
    folder=Path(c['linear_full'])
    manifest=json.loads((folder/'manifest.json').read_text());audit=json.loads((folder/'independent_replay_audit.json').read_text())
    assert manifest['data_hashes']==d.hashes and manifest['fit_interactions']==80621 and audit['status']=='passed'
    for f,h in audit['artifacts'].items():assert sha256(f)==h
    for f,h in manifest['source_sha256'].items():assert sha256(Path(manifest['source_root'])/f)==h
    assert sha256(folder/'full/model.pt')==c['linear_checkpoint_sha256']
    path=folder/('full' if full else 'validation')/'model.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
    rows=np.arange(len(d.users)) if full else d.train_rows;xx=d.matrix(rows,dtype=np.float32);active=np.flatnonzero(xx.any(0));assert active.tolist()==ck['active'];assert ck['fit_interactions']==len(rows) and ck['regularization']==100
    x=torch.tensor(xx[:,active],device='cuda');s=np.full(d.shape,-1e6,np.float32);s[:,active]=linear_predict(x,ck['weight'].cuda()).cpu().numpy()
    saved=path.parent/'component.npy';np.testing.assert_array_equal(s,np.load(saved))
    if not full:np.testing.assert_array_equal(s,np.load(c['linear_reference'])['scores'])
    return s,[path,saved,folder/'manifest.json',folder/'independent_replay_audit.json']
KEYS=['train','truth','mask','users','context','outer','outer_mask','outer_context','rating','fold_index','shape','base','outer_users','outer_items']
def load_inputs(c,full):
    p=Path(c['prepared_parent'])/'full/head_inputs.pt' if full else Path('report/round44/prepared.pt');old=torch.load(p,map_location='cpu',weights_only=False);q={k:old[k] for k in KEYS};del old
    for k in KEYS[:10]:q[k]=q[k].cuda()
    torch.testing.assert_close(q['rating']>0,q['truth'].bool());assert len(q['users'])==(3660 if full else 3050);return q,p
@torch.no_grad()
def teacher_for(c,q,full,seed):
    output=torch.zeros_like(q['truth']);assigned=torch.zeros(len(output),device='cuda');paths=[];proof=[]
    if full:
        audit=json.loads((Path(c['prepared_parent'])/'independent_replay_audit.json').read_text());assert audit['status']=='passed';sealed=audit['artifacts'];assert json.loads((Path(c['prepared_parent'])/'full/oof_audit.json').read_text())['status']=='passed'
    for fold in range(6 if full else 5):
        path=(Path(c['prepared_parent'])/'full/oof_teachers' if full else Path('report/round54/teachers'))/f'fold{fold}_seed{seed}.pt'
        if full:assert sha256(path)==sealed[str(path.resolve())]
        ck=torch.load(path,map_location='cuda',weights_only=True);assert ck['fold' if full else 'omitted_fold']==fold and ck['seed']==seed;held=q['fold_index']==fold;assert int(held.sum())==610;model=MappedLinear(q['shape'][0],'quadratic').cuda();model.load_state_dict(ck['state']);output[held]=model(q['train'][held],q['mask'][held],q['users'][held],q['context'][held]);assigned[held]+=1;paths.append(path);proof.append(dict(fold=fold,seed=seed,excluded_queries=610,checkpoint_sha256=sha256(path)))
    assert (assigned==1).all();return output,paths,proof

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=False);d=load_data('../data');source=Path(__file__).resolve().parents[1]
    selected=Path('report/round206/full/ce_easy20/audit.json');selected_audit=json.loads(selected.read_text());assert selected_audit['status']=='passed' and selected_audit['ndcg20']==c['selected_validation_ndcg20']
    for path,h in selected_audit['artifacts'].items():assert sha256(path)==h
    prior=Path(c['parent_reference_full']);pm=json.loads((prior/'manifest.json').read_text());pa=json.loads((prior/'independent_replay_audit.json').read_text());assert pm['data_hashes']==d.hashes and pm['fit_interactions']==80621 and pa['status']=='passed';sealed={**json.loads((prior/'input_hashes.json').read_text()),**pa['artifacts']}
    for f,h in sealed.items():assert sha256(f)==h
    for f,h in pm['source_sha256'].items():assert sha256(Path(pm['source_root'])/f)==h
    inputs=[a.config,Path(c['reference']),Path(c['reference_parent']),prior/'manifest.json',prior/'scores.npy',selected];allpaths=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();q,qp=load_inputs(c,full);inputs.append(qp);ctx=full_context(d) if full else context(d,d.train_rows,d.valid_rows);eligible=~ctx.seen&ctx.active[None];fixed,used=fixed_scores(c,q,ctx,full);inputs.extend(used);allpaths.extend(used);reference=np.load(prior/'scores.npy') if full else np.load(c['reference_parent'])['scores'];finals=[];checks=[]
        teachers={}
        for seed in c['seeds']:
            teacher,paths,proof=teacher_for(c,q,full,seed);teachers[seed]=(teacher,proof);inputs.extend(paths);allpaths.extend(paths)
            if not full:np.testing.assert_array_equal(teacher.cpu().numpy(),np.load(f'report/round77/oof_binary/teacher_seed{seed}.npy'))
        precision=confidence(torch.stack([teachers[seed][0] for seed in c["seeds"]]),q["mask"]);torch.save(precision.cpu(),stage/"confidence.pt");allpaths.append(stage/"confidence.pt")
        for kind in KINDS:
            folder=stage/kind;folder.mkdir();bag=[]
            for seed in c['seeds']:
                teacher,proof=teachers[seed];parent,pp=parent_state(c,full,seed);inputs.append(pp);allpaths.append(pp);m,loss=fit(q,teacher,parent,kind,seed,precision,c['epochs']);s=predict(m,q);state={k:v.detach().cpu() for k,v in m.state_dict().items()};path=folder/f'seed{seed}.pt';torch.save(dict(state=state,mode=MODES[kind],seed=seed,teacher_proof=proof,balance_trace=m.balance_trace,initial_losses=m.balance_initial,lookahead_trace=m.lookahead_trace),path);allpaths.append(path)
                if not full:
                    op=search_dir(kind)/f'seed{seed}.pt';old=torch.load(op,map_location='cpu',weights_only=True)['state'];inputs.append(op)
                    tp=search_dir(kind)/f"seed{seed}_trajectory.pt";inputs.append(tp);old_metadata=torch.load(tp,map_location="cpu",weights_only=True)
                    for previous,current in zip(old_metadata["balance_trace"],m.balance_trace):
                        assert previous.keys()==current.keys()
                        for key in previous:
                            if key=="task_losses":np.testing.assert_allclose(previous[key],current[key],atol=0,rtol=4*np.finfo(np.float32).eps)
                            elif key=="balancing_loss":assert abs(previous[key]-current[key])<=32*np.finfo(np.float32).eps*np.sum(np.abs(np.asarray(previous["weights"])*np.asarray(previous["base_norms"])))
                            else:assert previous[key]==current[key]
                    for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
                    for key in ['trajectory','before_sync','gradients']:torch.testing.assert_close(m.lookahead_trace[key],old_metadata[key],atol=0,rtol=0)
                r=Residual(d.shape[0],MODES[kind],parent).cuda();r.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state']);np.testing.assert_array_equal(s,predict(r,q));bag.append(s);checks.append(dict(kind=kind,seed=seed,loss=loss,parent_frozen=True,checkpoint_exact=True,validation_weights_exact=not full));print('FIT',full,kind,seed,loss,flush=True);del m,r,parent;gc.collect();torch.cuda.empty_cache()
            head=np.mean(bag,0);np.save(folder/'head.npy',head);score=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed;finals.append(score)
            if not full:
                with np.load(search_dir(kind)/'predictions.npz') as z:np.testing.assert_array_equal(head,z['head']);np.testing.assert_array_equal(score,z['scores'])
        score=.5*reference+.5*np.mean(finals,0);np.save(stage/"neural_scores.npy",score);component,component_paths=linear_component(c,d,full);inputs.extend(component_paths);score=.95*score+.05*transform(component,eligible,"rrf");np.save(stage/'scores.npy',score);ranks=topk(score,ctx.seen,ctx.active)
        if not full:
            with np.load(c['reference']) as z:np.testing.assert_array_equal(score,z['scores']);np.testing.assert_array_equal(ranks,z['rankings'])
            ndcg=ranking_metrics(ranks,d.targets())[0]['ndcg@20'];assert abs(ndcg-c['selected_validation_ndcg20'])<1e-12;dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,all12weights_and_ranks_exact=True,checks=checks))
        else:
            np.save(out/'scores.npy',score);csvcheck=write_submission(out/'recommendations.csv',d,ranks,ctx.seen);dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,served_users=588,validation_ndcg20=None,checks=checks))
        del q,teachers,teacher,finals,fixed,reference,score,bag;gc.collect();torch.cuda.empty_cache()
    allpaths.extend(Path(c['linear_full'])/stage/'model.pt' for stage in ['validation','full'])
    sealed.update({str(p.resolve()):sha256(p) for p in set(inputs)});dump(out/'input_hashes.json',sealed);rankers=[dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in set(allpaths)]+pm['rankers']
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256'])],data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=c['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=rankers,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvcheck)})
    dump(out/'manifest.json',manifest);dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
