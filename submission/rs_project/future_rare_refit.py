"""Replay the selected rare correction/extension, refit on all data and export."""
import argparse,gc,json,os,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from .data import load_data,sha256
from .io_utils import dump
from .personal_rating_refit import arrays,source_hashes
from .top_validation_models import SUPERVISION,head_prediction
from .mapped_linear import MappedLinear
from .rerank import context,inner_context
from .submission_bases import full_context
from .context_models import descriptors
from .common import weighted_history
from .rare_candidate import signals,Student
from .future_rare import *
from .evaluation import topk,ranking_metrics,write_submission


def cpu(q):
    if isinstance(q,torch.Tensor):return q.detach().cpu()
    if isinstance(q,dict):return {k:cpu(v) for k,v in q.items()}
    return q

def original_model(c,full,seed,nu):
    path=Path(c['parent_full'])/'full_heads'/f'seed{seed}.pt' if full else Path('report/round63/control')/f'seed{seed}.pt'
    ck=torch.load(path,map_location='cpu',weights_only=False);state=ck['state_dict'] if full else {k.removeprefix('core.'):v for k,v in ck['state'].items()};m=MappedLinear(nu,'quadratic').cuda();m.load_state_dict(state);m.requires_grad_(False);m.eval();return m,path

def fixed_scores(c,q,ctx,full):
    finals=[];checks=[];eligible=~ctx.seen&ctx.active[None]
    for kind in SUPERVISION:
        if full:
            bag=[]
            for path in sorted((Path(c['parent_batch'])/'full'/kind).glob('seed*.pt')):
                ck=torch.load(path,map_location='cpu',weights_only=False);m=MappedLinear(q['shape'][0],'quadratic').cuda();m.load_state_dict(ck['state_dict']);m.eval();bag.append(head_prediction(m,q));checks.append(path)
            head=np.mean(bag,0);np.testing.assert_array_equal(head,np.load(Path(c['parent_batch'])/'full'/kind/'head.npy'));del m,bag
        else:head=arrays(Path('report/round51')/kind/'predictions.npz')['scores']
        finals.append(.6*q['base']+.4*transform(head,eligible,'rrf'))
    return np.mean(finals,axis=0),checks

def stage_entries(data,c,full):
    cache=Path(c['historical_features']);meta=json.loads((cache/'features.json').read_text());entries=meta['checks']+([dict(fold='serving')] if full else [])
    result=[]
    for e in entries:
        name=e['fold'];serving=(name=='serving') if full else name=='outer'
        ctx=full_context(data) if name=='serving' else (context(data,data.train_rows,data.valid_rows) if name=='outer' else inner_context(data,e['fraction']))
        row=arrays(Path(c['full_feature_cache'])/'full_features.npz' if name=='serving' else cache/(name+'.npz'));result.append((name,serving,ctx,row))
    return result

def prepare_head(data,c,full,stage):
    q=torch.load(Path(c['prepared_parent'])/('full' if full else 'validation')/'head_inputs.pt',map_location='cpu',weights_only=False)
    if not full:
        old=torch.load('report/round63/prepared.pt',map_location='cpu',weights_only=False)
        for k in ['train','truth','mask','users','context','outer','outer_mask','outer_context']:torch.testing.assert_close(q[k],old[k],atol=0,rtol=0)
    rows=[];pops=[];checks=[]
    for name,serving,ctx,row in stage_entries(data,c,full):
        if name!='serving':assert not np.intersect1d(ctx.data.train_rows,data.valid_rows).size
        cache=stage.parent/'future';proof=json.loads((cache/'audit.json').read_text());assert proof['status']=='passed'
        for suffix in ['.pt','.npy']:
            source=cache/(name+'_future'+suffix);assert sha256(source)==proof['artifacts'][source.name];(stage/source.name).symlink_to(source.resolve())
        ck=stage/(name+'_future.pt');future=np.load(stage/(name+'_future.npy'))
        if not full:
            with np.load('report/round63/'+name+'_scores.npz') as z:np.testing.assert_allclose(future,z['prior'],atol=1e-10,rtol=1e-10)
        f=correction_features(future,~ctx.seen&ctx.active[None],row['users'],row['items']);pop=ctx.x.sum(0)[row['items']]
        if serving:of=f;op=pop
        else:rows.append(f);pops.append(pop)
        checks.append(dict(fold=name,fit_interactions=len(ctx.data.train_rows),serving=serving,prefix_sha256=__import__('hashlib').sha256(ctx.data.train_rows.astype('<i8').tobytes()).hexdigest(),checkpoint=str(ck.resolve()),checkpoint_sha256=sha256(ck)));print('FUTURE',full,name,flush=True);del future;gc.collect();torch.cuda.empty_cache()
    raw=np.concatenate(rows).astype(np.float64);mean=raw.mean(0);std=raw.std(0).clip(1e-8)
    def padded(values,mask):
        a=np.zeros((*mask.shape,2),np.float32);a[mask.numpy()]=np.clip((values-mean)/std,-10,10);return torch.from_numpy(a)
    q['extra']=padded(raw,q['mask']);q['outer_extra']=padded(of.astype(np.float64),q['outer_mask']);q['new_pop']=torch.zeros(q['mask'].shape);q['new_pop'][q['mask']]=torch.tensor(np.concatenate(pops));q['outer_new_pop']=torch.zeros(q['outer_mask'].shape);q['outer_new_pop'][q['outer_mask']]=torch.tensor(op);q['extra_mean']=mean;q['extra_std']=std
    if not full:
        torch.testing.assert_close(q['extra'],old['extra'][:,:,:2],atol=0,rtol=0);torch.testing.assert_close(q['outer_extra'],old['outer_extra'][:,:,:2],atol=0,rtol=0);del old
    torch.save(q,stage/'head_inputs.pt');dump(stage/'prefix_checks.json',checks)
    for k in ['train','truth','mask','users','context','outer','outer_mask','outer_context','extra','outer_extra','new_pop','outer_new_pop']:q[k]=q[k].cuda()
    return q

def corrected_teacher(data,c,full,stage,q):
    trains=[];outers=[];checks=[];base_heads=[]
    for seed in c['seeds']:
        parent,path=original_model(c,full,seed,data.shape[0])
        with torch.no_grad():t=parent(q['train'],q['mask'],q['users'],q['context']);o=parent(q['outer'],q['outer_mask'],torch.arange(data.shape[0],device='cuda'),q['outer_context'])
        core_before={k:v.detach().clone() for k,v in parent.state_dict().items()};m,loss=fit_correction(q,t,seed,c['correction_epochs']);state={k:v.detach().cpu() for k,v in m.state_dict().items()};ck=stage/f'correction_seed{seed}.pt';torch.save(dict(state=state,seed=seed),ck)
        if not full:
            original=torch.load(f'report/round64/frozen_global_rare/seed{seed}.pt',map_location='cpu',weights_only=True)['state']
            for k,v in state.items():torch.testing.assert_close(v,original[k],atol=0,rtol=0)
        replay=RareCorrection().cuda();replay.load_state_dict(torch.load(ck,map_location='cuda',weights_only=True)['state'])
        with torch.no_grad():a=t+m(q['extra'],q['context'],q['new_pop']);b=o+m(q['outer_extra'],q['outer_context'],q['outer_new_pop']);br=o+replay(q['outer_extra'],q['outer_context'],q['outer_new_pop']);torch.testing.assert_close(b,br,atol=0,rtol=0);nonrare=q['outer_mask']&~((q['outer_new_pop']>=1)&(q['outer_new_pop']<=5));torch.testing.assert_close(b[nonrare],o[nonrare],atol=0,rtol=0)
        for k,v in parent.state_dict().items():torch.testing.assert_close(v,core_before[k],atol=0,rtol=0)
        trains.append(a.cpu().numpy());outers.append(b.cpu().numpy());base_heads.append(o[q['outer_mask']].cpu().numpy());checks.append(dict(seed=seed,loss=loss,old_weights_frozen=True,nonrare_scores_exact=True,checkpoint_exact=True));print('CORRECTION',full,seed,loss,flush=True);del parent,m,replay,t,o,a,b,br;gc.collect();torch.cuda.empty_cache()
    t=np.mean(trains,0);o=np.mean(outers,0);head=np.full(data.shape,-1e6,np.float32);head[q['outer_users'],q['outer_items']]=o[q['outer_mask'].cpu().numpy()]
    if not full:np.testing.assert_array_equal(head,arrays('report/round64/frozen_global_rare/predictions.npz')['head'])
    else:
        base=np.full(data.shape,-1e6,np.float32);base[q['outer_users'],q['outer_items']]=np.mean(base_heads,0);np.testing.assert_array_equal(base,np.load(Path(c['parent_full'])/'head.npy'))
    np.save(stage/'corrected_head.npy',head)
    for a,mask in [(t,q['mask'].cpu().numpy()),(o,q['outer_mask'].cpu().numpy())]:a-=(a*mask).sum(1,keepdims=True)/mask.sum(1,keepdims=True)
    np.savez_compressed(stage/'teachers.npz',train=t,outer=o);return t,o,checks

def prepare_extension(data,c,full,stage,q,t,o):
    rows=[];checks=[];offset=0
    for name,serving,ctx,row in stage_entries(data,c,full):
        future=np.load(stage/(name+'_future.npy'));x=torch.tensor(ctx.x,device='cuda',dtype=torch.float64);recent=torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64)
        with torch.no_grad():scores=signals(x,recent)
        np.savez_compressed(stage/(name+'_signals.npz'),**scores);old=np.zeros(data.shape,bool);old[row['users'],row['items']]=True;pool,union=expansion_pools(future,scores,old,~ctx.seen&ctx.active[None],ctx.x.sum(0));us,it=np.nonzero(union);f,names=expansion_features(ctx,scores,future,us,it);teacher=np.zeros(data.shape,np.float32);mask=q['outer_mask'] if serving else q['mask'][offset:offset+data.shape[0]];values=o if serving else t[offset:offset+data.shape[0]];teacher[row['users'],row['items']]=values[mask.cpu().numpy()];truth=np.zeros(data.shape,bool);used=[]
        if not serving:
            for u,h in enumerate(ctx.histories):
                ix=ctx.data.valid_rows[ctx.data.users[ctx.data.valid_rows]==u]
                if name!='outer':ix=ix[:int(np.ceil(len(h)*.25))]
                truth[u,data.items[ix]]=True;used.extend(ix)
            if not full:assert not np.intersect1d(used,data.valid_rows).size
            np.testing.assert_array_equal(truth[row['users'],row['items']],q['truth'][offset:offset+data.shape[0]][mask].cpu().numpy().astype(bool));offset+=data.shape[0]
        assert not (truth&ctx.seen).any()
        r=dict(features=f,old=old[us,it],truth=truth[us,it].astype(np.float32),teacher=teacher[us,it],pop=ctx.x.sum(0)[it],users=us,items=it,groups=union.sum(1),pool=pool[us,it],context=descriptors(ctx));np.savez_compressed(stage/(name+'_rows.npz'),**r)
        if not full:
            prior=arrays('report/round65/'+name+'_rows.npz')
            for k in ['features','old','truth','teacher','pop','users','items','groups','context']:np.testing.assert_array_equal(r[k],prior[k])
            np.testing.assert_array_equal(r['pool'],prior['pools'][0])
        if serving:outer=r
        else:rows.append(r)
        checks.append(dict(fold=name,fit_interactions=len(ctx.data.train_rows),target_rows=len(used),old_candidates=int(old.sum()),deployed_candidates=int(pool.sum()),normalization_candidates=int(union.sum())));print('EXTENSION',full,name,flush=True);del x,recent,scores,future;gc.collect();torch.cuda.empty_cache()
    assert offset==len(q['users']);f=np.concatenate([r['features'] for r in rows]);mean=f.mean(0);std=f.std(0).clip(.001);ctx=np.concatenate([r['context'] for r in rows]);cm=ctx.mean(0);cs=ctx.std(0).clip(.001);a=pack(rows,mean,std,cm,cs);b=pack([outer],mean,std,cm,cs);xx=a['x'][a['old']].double().cuda();z=torch.cat([torch.ones(len(xx),1,device='cuda',dtype=torch.float64),xx,xx.square().clamp_max(16)/4],1);y=a['teacher'][a['old']].double().cuda();init=torch.linalg.solve(z.T@z+torch.eye(z.shape[1],device='cuda',dtype=z.dtype),z.T@y).float().cpu()
    result=dict(train=a,outer=b,init=init,mean=mean,std=std,context_mean=cm,context_std=cs,shape=data.shape,checks=checks,feature_names=names)
    if not full:
        prior=torch.load('report/round65/prepared.pt',map_location='cpu',weights_only=False)
        for k in ['init','mean','std','context_mean','context_std']:np.testing.assert_array_equal(result[k],prior[k])
        for name in ['train','outer']:
            for k,v in result[name].items():torch.testing.assert_close(v,prior[name]['pools'][0] if k=='pool' else prior[name][k],atol=0,rtol=0)
    torch.save(result,stage/'extension_inputs.pt');return result

def precompute_future(data,c,out):
    assert '3090' in torch.cuda.get_device_name()
    out.mkdir(parents=True,exist_ok=False);cache=out/'future';cache.mkdir();checks=[]
    for name,serving,ctx,row in stage_entries(data,c,True):
        x=torch.tensor(ctx.x,device='cuda',dtype=torch.float64);state=fit_future(x,ctx.histories,c['reg']);path=cache/(name+'_future.pt');torch.save(state,path);future=predict_future(x,state).cpu().numpy();replay=predict_future(x,torch.load(path,map_location='cpu',weights_only=True)).cpu().numpy();np.testing.assert_array_equal(future,replay)
        exact=None
        if not serving:
            with np.load('report/round63/'+name+'_scores.npz') as z:np.testing.assert_array_equal(future,z['prior']);exact=True
        np.save(cache/(name+'_future.npy'),future);checks.append(dict(fold=name,fit_rows=len(ctx.data.train_rows),original_scores_exact=exact,checkpoint_replay_exact=True));print('CANONICAL_FUTURE',name,flush=True);del x,state,future,replay;gc.collect();torch.cuda.empty_cache()
    dump(cache/'audit.json',dict(status='passed',checks=checks,job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),artifacts={p.name:sha256(p) for p in cache.iterdir() if p.suffix in ['.pt','.npy']},source_sha256=sha256(Path(__file__).with_name('future_rare.py'))))

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['future','refit'],default='refit');a=p.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;data=load_data('../data')
    if a.stage=='future':precompute_future(data,c,out);return
    assert out.is_dir() and json.loads((out/'future/audit.json').read_text())['status']=='passed';source=Path(__file__).resolve().parents[1];sealed={};parents=[]
    for path in [Path(c['parent_full'])/'manifest.json',Path(c['parent_batch'])/'v43/manifest.json']:
        m=json.loads(path.read_text());assert m['data_hashes']==data.hashes and m['fit_interactions']==len(data.users);parents.append(m);sealed[str(path.resolve())]=sha256(path)
        for f,h in m['source_sha256'].items():assert sha256(Path(m['source_root'])/f)==h
        for r in m['rankers']:assert sha256(r['checkpoint'])==r['checkpoint_sha256'];sealed[r['checkpoint']]=r['checkpoint_sha256']
    for path in ['report/round63/audit.json','report/round64/audit.json','report/round65/cycle_handoff.json','report/round65/precision_audit.json']:
        assert json.loads(Path(path).read_text())['status']=='passed';sealed[str(Path(path).resolve())]=sha256(path)
    inputs=[a.config,Path(c['reference']),Path('report/round63/prepared.pt'),Path('report/round65/prepared.pt')]+list(Path(c['historical_features']).glob('*.npz'))+[Path(c['historical_features'])/'features.json',Path(c['prepared_parent'])/'validation/head_inputs.pt',Path(c['prepared_parent'])/'full/head_inputs.pt',Path(c['full_feature_cache'])/'full_features.npz']
    for root in ['report/round63/control','report/round64/frozen_global_rare','report/round65/future_rare_expansion']:inputs+=list(Path(root).glob('seed*.pt'))
    sealed.update({str(p.resolve()):sha256(p) for p in inputs});dump(out/'input_hashes.json',sealed);rankers=[];stagechecks=[]
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();q=prepare_head(data,c,full,stage);t,o,correction_checks=corrected_teacher(data,c,full,stage,q);ctx=full_context(data) if full else context(data,data.train_rows,data.valid_rows);fixed,parents_used=fixed_scores(c,q,ctx,full);base=q['base'];r=prepare_extension(data,c,full,stage,q,t,o);del q,t,o;gc.collect();torch.cuda.empty_cache();r=to_device(r);bag=[];checks=[]
        for seed in c['seeds']:
            model,loss=fit_student(r,seed,c['student_epochs']);values=infer_student(model,r['outer']);state={k:v.detach().cpu() for k,v in model.state_dict().items()};path=stage/f'student_seed{seed}.pt';torch.save(state,path)
            if not full:
                old=torch.load(Path(c['reference']).parent/f'seed{seed}.pt',map_location='cpu',weights_only=True)
                for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
            replay=Student(data.shape[0],r['init']);replay.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));np.testing.assert_array_equal(values,infer_student(replay,r['outer']));bag.append(values);checks.append(dict(seed=seed,loss=loss,checkpoint_exact=True));print('STUDENT',full,seed,loss,flush=True);del model,replay;gc.collect();torch.cuda.empty_cache()
        head=dense(np.mean(bag,0),r['outer'],data.shape);score=.5*(.6*base+.4*transform(head,~ctx.seen&ctx.active[None],'rrf'))+.5*fixed;np.save(stage/'head.npy',head);np.save(stage/'scores.npy',score);ranks=topk(score,ctx.seen,ctx.active)
        if not full:
            old=arrays(c['reference']);np.testing.assert_array_equal(head,old['head']);np.testing.assert_array_equal(score,old['scores']);np.testing.assert_array_equal(ranks,old['rankings']);ndcg=ranking_metrics(ranks,data.targets())[0]['ndcg@20'];assert abs(ndcg-c['selected_validation_ndcg20'])<1e-12;dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,corrections=correction_checks,students=checks,features_weights_scores_ranks_exact=True))
        else:
            np.save(out/'scores.npy',score);csvchecks=write_submission(out/'recommendations.csv',data,ranks,ctx.seen);rankers=parents_used+[Path(c['parent_full'])/'full_heads'/f'seed{s}.pt' for s in c['seeds']]+list(stage.glob('*_seed*.pt'))+list(stage.glob('*_future.pt'));dump(out/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,validation_ndcg20=None,corrections=correction_checks,students=checks))
        del r,bag,head,score,fixed;gc.collect();torch.cuda.empty_cache()
    manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=m['source_root'],source_sha256=m['source_sha256']) for m in parents]+sum([m.get('stage_sources',[]) for m in parents],[]),data_hashes=data.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=c['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=c,rankers=[dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in rankers],root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=c['keyword']),checks=csvchecks)})
    dump(out/'manifest.json',manifest)
    for p,h in sealed.items():assert sha256(p)==h
    dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
