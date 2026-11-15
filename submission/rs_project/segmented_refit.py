"""Reproduce and refit the ten frozen, high-validation submission recipes."""
import argparse,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .rerank import context,inner_context
from .submission_bases import full_context
from .common import weighted_history
from .personal_rating_refit import arrays,source_hashes
from .top_validation_refit import head_inputs,cpu
from .top_validation_models import SUPERVISION,fit_head,head_prediction
from .mapped_linear import MappedLinear
from .rare_candidate import signals,pack_rows,to_device,dense,Student
from .segmented_models import KINDS,SegmentedHead,fit_segmented,head_predict,fused_pool,fit_rare,rare_predict
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump


def add_segments(data,c,q,full,out):
    cache=Path(c['historical_features']);meta=json.loads((cache/'features.json').read_text());entries=meta['checks'] if full else meta['checks'][:-1]
    hist=[];prior=[];pops=[];offset=0;known=data.matrix(np.arange(len(data.users)) if full else data.train_rows,dtype=bool)
    for entry in entries:
        ctx=context(data,data.train_rows,[]) if entry['fold']=='outer' else inner_context(data,entry['fraction'])
        row=arrays(cache/(entry['fold']+'.npz'));pops.extend(ctx.x.sum(0)[row['items']])
        for u,h in enumerate(ctx.histories):
            rows=ctx.data.train_rows[ctx.data.users[ctx.data.train_rows]==u];hist.append(len(h));prior.append(((data.ratings[rows]<=2.5).sum()+2)/(len(h)+4))
        offset+=data.shape[0]
    assert offset==len(q['users']);ctx=full_context(data) if full else context(data,data.train_rows,[]);op=[]
    for u in range(data.shape[0]):
        rows=ctx.data.train_rows[ctx.data.users[ctx.data.train_rows]==u];op.append(((data.ratings[rows]<=2.5).sum()+2)/(len(rows)+4))
    # Reconstruct historical target ratings from the same verified query recipe.
    from .personal_rating_refit import historical
    flat=historical(data,cache,include_last=full)
    q['pop']=torch.zeros_like(q['truth']);q['pop'][q['mask']]=torch.tensor(np.asarray(pops),device='cuda',dtype=torch.float32)
    q['rating']=torch.zeros_like(q['truth']);q['rating'][q['mask']]=torch.tensor(flat['ratings']/5,device='cuda',dtype=torch.float32)
    for key,value in [('history',hist),('prior',prior),('outer_history',ctx.x.sum(1)),('outer_prior',op)]:q[key]=torch.tensor(np.asarray(value),device='cuda',dtype=torch.float32)
    q['history_group']=torch.bucketize(q['history'],torch.tensor([20.,50.,100.,200.],device='cuda'),right=False)
    if not full:
        previous=torch.load('report/round57/extra.pt',map_location='cpu',weights_only=False)
        for key in ['history','prior','outer_history','outer_prior']:torch.testing.assert_close(q[key].cpu(),previous[key],atol=0,rtol=0)
        old=torch.load('report/round44/prepared.pt',map_location='cpu',weights_only=False)
        for key in ['pop','rating']:torch.testing.assert_close(q[key].cpu(),old[key],atol=0,rtol=0)
        q['oof_teacher']=previous['oof_teacher'].cuda()
    else:
        folder=out/'oof_teachers';folder.mkdir();values=torch.zeros_like(q['truth']);counts=torch.zeros(len(values),device='cuda',dtype=torch.int64);checks=[]
        for fold in range(int(q['fold_index'].max())+1):
            held=q['fold_index']==fold;bag=[]
            for seed in c['fit']['seeds']:
                m,_,loss=fit_head(q,'temporal_jackknife',seed,c['fit'],fold)
                with torch.no_grad():p=m(q['train'][held],q['mask'][held],q['users'][held],q['context'][held])
                state={k:v.detach().cpu() for k,v in m.state_dict().items()};path=folder/f'fold{fold}_seed{seed}.pt';torch.save(dict(state=state,fold=fold,seed=seed),path)
                replay=MappedLinear(data.shape[0],'quadratic').cuda();replay.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state'])
                with torch.no_grad():torch.testing.assert_close(replay(q['train'][held],q['mask'][held],q['users'][held],q['context'][held]),p,atol=0,rtol=0)
                bag.append(p);checks.append(dict(fold=fold,seed=seed,loss=loss,omitted_queries=int(held.sum()),checkpoint_exact=True));del m,replay;gc.collect();torch.cuda.empty_cache()
            values[held]=torch.stack(bag).mean(0);counts[held]+=1;print('OOF_FOLD_COMPLETE',fold,flush=True)
        assert (counts==1).all();mask=q['mask'];values=values-(values*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True);q['oof_teacher']=values
        dump(out/'oof_audit.json',dict(status='passed',folds=6,queries=3660,checks=checks))
    return q


def archived_components(data,c,q,full):
    eligible=~(full_context(data).seen if full else data.matrix(data.train_rows,dtype=bool))&(full_context(data).active if full else data.matrix(data.train_rows,dtype=bool).any(0))[None]
    heads={};final={}
    for kind in SUPERVISION:
        if full:
            bag=[]
            for path in sorted((Path(c['parent_batch'])/'full'/kind).glob('seed*.pt')):
                ck=torch.load(path,map_location='cpu',weights_only=False);m=MappedLinear(data.shape[0],'quadratic').cuda();m.load_state_dict(ck['state_dict']);m.eval();bag.append(head_prediction(m,q))
            heads[kind]=np.mean(bag,0);np.testing.assert_array_equal(heads[kind],np.load(Path(c['parent_batch'])/'full'/kind/'head.npy'));del m,bag
        else:heads[kind]=arrays(Path('report/round51')/kind/'predictions.npz')['scores']
        final[kind]=.6*q['base']+.4*transform(heads[kind],eligible,'rrf')
    parent=Path(c['parent_full']);macro=np.load(parent/'head.npy') if full else arrays('report/round44/query_macro_weight/predictions.npz')['scores']
    anchor=np.load(Path(c['rare_parent_full'])/'scores.npy') if full else arrays('report/round48/ease_tail_expansion/predictions.npz')['blend']
    fixed=np.mean([final[k] for k in SUPERVISION],axis=0)
    scores=dict(anchor_jackknife=.5*anchor+.5*final['temporal_jackknife'],anchor_independent=.5*anchor+.5*final['macro_independent_positive'],three_objective_heads=.6*q['base']+.4*transform(np.mean([macro,heads['censor_later_positives'],heads['macro_independent_positive']],axis=0),eligible,'rrf'))
    if not full:np.testing.assert_array_equal(.5*anchor+.5*fixed,arrays('report/round52/anchor_supervision_consensus/predictions.npz')['scores'])
    return fixed,scores


def prepare_rare(data,c,full):
    root=Path(c['rare_parent_full']) if full else Path('report/round48');q=torch.load(root/'prepared.pt',map_location='cpu',weights_only=False)
    meta=json.loads((Path(c['historical_features'])/'features.json').read_text());entries=meta['checks']+([dict(fold='serving')] if full else []);rows=[]
    for e in entries:
        name=e['fold'];r=arrays(root/(name+'_rows.npz'));ctx=full_context(data) if name=='serving' else (context(data,data.train_rows,[]) if name=='outer' else inner_context(data,e['fraction']))
        with torch.no_grad():raw=signals(torch.tensor(ctx.x,device='cuda',dtype=torch.float64),torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64))
        for key,value in arrays(root/(name+'_signals.npz')).items():np.testing.assert_allclose(raw[key],value,atol=1e-10,rtol=1e-10)
        old=np.zeros(data.shape,bool);old[r['users'],r['items']]=r['old'];pool=fused_pool(raw,old,~ctx.seen&ctx.active[None],ctx.x.sum(0));union=np.zeros(data.shape,bool);union[r['users'],r['items']]=True
        assert not (pool&~union).any() and not (pool&ctx.seen).any();r['pool']=pool[r['users'],r['items']]
        if not full:np.testing.assert_array_equal(r['pool'],r['pools'][3]);np.testing.assert_array_equal(r['pool'],r['pools'][4])
        rows.append(r);del raw
    for name,rrr in [('train',rows[:-1]),('outer',rows[-1:])]:
        packed=pack_rows(rrr,q['mean'],q['std'],q['context_mean'],q['context_std'])
        for key,value in packed.items():
            if key!='pool':torch.testing.assert_close(value,q[name][key],atol=0,rtol=0)
            elif not full:torch.testing.assert_close(value,q[name]['pools'][3],atol=0,rtol=0)
        q[name]=packed
    return q


def fit_selected(q,c,kind,out,full,rare=False):
    out.mkdir();bag=[];checks=[]
    for seed in c['fit']['seeds']:
        m,p,loss=fit_rare(q,kind,seed,c['rare_epochs']) if rare else fit_segmented(q,kind,seed,c['fit'])
        state={k:v.detach().cpu() for k,v in m.state_dict().items()};check=dict(seed=seed,loss=loss)
        if not full:
            old=torch.load(Path('report/round48' if rare else 'report/round57')/kind/f'seed{seed}.pt',map_location='cpu',weights_only=False)
            old=old if rare else {k:v for k,v in old['state'].items() if k!='strength'}
            assert state.keys()==old.keys()
            for k,v in state.items():torch.testing.assert_close(v,old[k],atol=5e-6,rtol=1e-5)
            check['reference_max_weight_error']=max(float((v-old[k]).abs().max()) for k,v in state.items())
        path=out/f'seed{seed}.pt';torch.save(dict(state=state,kind=kind,seed=seed,config=c),path)
        r=Student(q['shape'][0],q['init']) if rare else SegmentedHead(q['shape'][0],kind).cuda()
        r.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state'])
        np.testing.assert_array_equal(rare_predict(r,q['outer']) if rare else head_predict(r,q),p)
        check['checkpoint_prediction_exact']=True;checks.append(check);bag.append(p)
        print('FIT',kind,'full' if full else 'validation',check,flush=True)
        del m,r;gc.collect();torch.cuda.empty_cache()
    head=dense(np.mean(bag,0),q['outer'],q['shape']) if rare else np.mean(bag,0)
    if not full:
        ref=arrays(Path('report/round48' if rare else 'report/round57')/kind/'predictions.npz')
        np.testing.assert_allclose(head,ref['scores' if rare else 'head'],atol=5e-6,rtol=1e-5)
    np.save(out/'head.npy',head);return head,checks


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=False);data=load_data('../data');source=Path(__file__).resolve().parents[1]
    parents=[];sealed={};inputs=[a.config,Path('report/round57/extra.pt'),Path('report/round44/prepared.pt'),Path('report/round51/extra.pt')]
    for parent in [Path(c['parent_full']),Path(c['rare_parent_full']),Path(c['parent_batch'])]:
        mp=parent/'manifest.json' if (parent/'manifest.json').exists() else parent/'v43/manifest.json'
        m=json.loads(mp.read_text());assert m['data_hashes']==data.hashes and m['fit_interactions']==len(data.users)==80621
        audit=json.loads((parent/'independent_replay_audit.json').read_text());assert audit['status']=='passed'
        oldseal={**json.loads((parent/'input_hashes.json').read_text()),**audit.get('artifacts',{})}
        oldseal.update({r['checkpoint']:r['checkpoint_sha256'] for r in m.get('rankers',[])})
        for path,h in oldseal.items():assert sha256(path)==h,path
        sealed.update(oldseal)
        for name,h in m['source_sha256'].items():assert sha256(Path(m['source_root'])/name)==h
        parents.append(m);inputs.extend([mp,parent/'input_hashes.json',parent/'independent_replay_audit.json',parent/'head.npy' if (parent/'head.npy').exists() else parent/'full/head_inputs.pt'])
        if (parent/'scores.npy').exists():inputs.append(parent/'scores.npy')
    inputs+=list(Path(c['historical_features']).glob('*.npz'))+[Path(c['historical_features'])/'features.json']
    for root in [Path('report/round48'),Path(c['rare_parent_full'])]:inputs+=list(root.glob('*_rows.npz'))+list(root.glob('*_signals.npz'))+[root/'prepared.pt']
    for kind in SUPERVISION:inputs.append(Path('report/round51')/kind/'predictions.npz')
    inputs+=[Path('report/round44/query_macro_weight/predictions.npz'),Path('report/round48/ease_tail_expansion/predictions.npz'),Path('report/round52/anchor_supervision_consensus/predictions.npz')]
    for e in c['exports']:
        inputs.append(Path(e['reference']));inputs+=list(Path(e['reference']).parent.glob('seed*.pt'))
    sealed.update({str(path.resolve()):sha256(path) for path in inputs});dump(out/'input_hashes.json',sealed)
    validation={};full_scores={};allchecks={}
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();q,ctx=head_inputs(data,c,full);q=add_segments(data,c,q,full,stage);torch.save(cpu(q),stage/'head_inputs.pt')
        eligible=~ctx.seen&ctx.active[None];fixed,scores=archived_components(data,c,q,full);checks={}
        for kind in c['selected_heads']:
            head,checks[kind]=fit_selected(q,c,kind,stage/kind,full)
            scores[kind]=.5*(.6*q['base']+.4*transform(head,eligible,'rrf'))+.5*fixed
        del q,head,fixed;gc.collect();torch.cuda.empty_cache()
        q=prepare_rare(data,c,full);torch.save(q,stage/'rare_inputs.pt');q=to_device(q)
        for kind in ['union_rare_weight','union_boundary_ranking']:
            head,checks[kind]=fit_selected(q,c,kind,stage/kind,full,rare=True)
            scores[kind]=.6*q['base']+.4*transform(head,eligible,'rrf')
        del q,head;gc.collect();torch.cuda.empty_cache()
        for e in c['exports']:
            score=scores[e['method']];ranks=topk(score,ctx.seen,ctx.active)
            if not full:
                ref=arrays(e['reference']);np.testing.assert_array_equal(ranks,ref['rankings'])
                ndcg=ranking_metrics(ranks,data.targets())[0]['ndcg@20'];assert abs(ndcg-e['validation_ndcg20'])<1e-12
                validation[e['version']]=dict(ndcg20=ndcg,exact_validation_ranks=True);print('VALIDATION',e['version'],ndcg,flush=True)
            else:full_scores[e['version']]=score
        allchecks['full' if full else 'validation']=checks;del scores;gc.collect();torch.cuda.empty_cache()
    dump(out/'extraction_audit.json',dict(status='passed',models=validation,checkpoints=allchecks['validation']))
    dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,checkpoints=allchecks['full'],validation_ndcg20=None))
    checkpoints=list((out/'full').glob('*/*.pt'));rankers=[dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)) for path in checkpoints]
    for m in parents:rankers.extend(m.get('rankers',[]))
    sealed.update({str(path.resolve()):sha256(path) for path in (out/'full').glob('*.pt')});dump(out/'input_hashes.json',sealed);ctx=full_context(data);manifests=[]
    for e in c['exports']:
        folder=out/e['version'];folder.mkdir();score=full_scores[e['version']];np.save(folder/'scores.npy',score)
        checks=write_submission(folder/'recommendations.csv',data,topk(score,ctx.seen,ctx.active),ctx.seen)
        manifest=dict(run_id=out.name+'_'+e['version'],status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=m['source_root'],source_sha256=m['source_sha256']) for m in parents],data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=e['validation_ndcg20'],validation_ndcg20=None,quota_utc_date='2026-11-15',selected_export=e,config=c,batch_root=str(out.resolve()),root_scores=str((folder/'scores.npy').resolve()),root_scores_sha256=sha256(folder/'scores.npy'),rankers=rankers,submissions={'hybrid_ensemble':dict(path=str((folder/'recommendations.csv').resolve()),sha256=sha256(folder/'recommendations.csv'),parameters=dict(keyword=e['keyword']),checks=checks)})
        dump(folder/'manifest.json',manifest);manifests.append(str((folder/'manifest.json').resolve()))
    for path,h in sealed.items():assert sha256(path)==h,path
    dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],manifests=manifests,validation_ndcg20=None));print('COMPLETE',json.dumps(manifests),flush=True)

if __name__=='__main__':main()
