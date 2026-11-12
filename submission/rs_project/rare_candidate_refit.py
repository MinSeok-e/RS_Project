"""Verify the selected EASE candidate model, refit its extension, and export CSV."""
import argparse,gc,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256
from .rerank import context,inner_context
from .submission_bases import full_context
from .common import weighted_history
from .context_models import descriptors
from .context_refit import stats_for
from .personal_rating_refit import arrays,historical,source_hashes
from .mapped_linear import MappedLinear
from .neural_ranker import pack
from .ensemble import transform
from .evaluation import topk,ranking_metrics,write_submission
from .io_utils import dump
from .rare_candidate import signals,candidate_pools,features,pack_rows,phi,Student,to_device,fit,infer,dense


def validation(data,c,out):
    q=torch.load(c['validation_prepared'],map_location='cpu',weights_only=False)
    rows=[];root=Path(c['validation_raw_rows']);meta=json.loads((Path(c['historical_features'])/'features.json').read_text())
    for e in meta['checks']:
        name=e['fold'];r=arrays(root/(name+'_rows.npz'));r['pool']=r.pop('pools')[0];rows.append(r)
    # Rebuild candidate/preprocessing representation from the archived raw rows.
    for name,rr in [('train',rows[:-1]),('outer',rows[-1:])]:
        recreated=pack_rows(rr,q['mean'],q['std'],q['context_mean'],q['context_std'])
        for k,v in recreated.items():
            torch.testing.assert_close(v,q[name]['pools'][0] if k=='pool' else q[name][k],atol=0,rtol=0)
        q[name]=recreated
    ctx=context(data,data.train_rows,[]);old=arrays(Path(c['historical_features'])/'outer.npz');oldmask=np.zeros(data.shape,bool);oldmask[old['users'],old['items']]=True
    with torch.no_grad():raw=signals(torch.tensor(ctx.x,device='cuda',dtype=torch.float64),torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64))
    for key,value in arrays(root/'outer_signals.npz').items():np.testing.assert_allclose(raw[key],value,atol=1e-10,rtol=1e-10)
    pool,union=candidate_pools(raw,oldmask,~ctx.seen&ctx.active[None],ctx.x.sum(0));us,it=np.nonzero(union);r=rows[-1];np.testing.assert_array_equal(us,r['users']);np.testing.assert_array_equal(it,r['items']);np.testing.assert_array_equal(pool[us,it],r['pool']);f,names=features(ctx,raw,us,it);np.testing.assert_array_equal(f,r['features'])
    q=to_device(q);folder=out/'validation_heads';folder.mkdir();bag=[];checks=[]
    for seed in c['fit']['seeds']:
        p,state,loss=fit(q,seed,c['fit']['epochs']);torch.save(state,folder/f'seed{seed}.pt');oldstate=torch.load(Path(c['validation_heads'])/f'seed{seed}.pt',map_location='cpu',weights_only=True)
        for key,value in state.items():torch.testing.assert_close(value,oldstate[key],atol=1e-6,rtol=1e-5)
        err=max(float((value-oldstate[key]).abs().max()) for key,value in state.items());checks.append(dict(seed=seed,max_weight_error=err,loss=loss));bag.append(p);print('VALIDATION_SEED',checks[-1],flush=True)
    head=dense(np.mean(bag,0),q['outer'],data.shape);eligible=~ctx.seen&ctx.active[None];score=.6*q['base']+.4*transform(head,eligible,'rrf');ref=arrays(c['validation_predictions']);np.testing.assert_allclose(head,ref['scores'],atol=5e-6,rtol=1e-5);ranks=topk(score,ctx.seen,ctx.active);np.testing.assert_array_equal(ranks,ref['rankings']);ndcg=ranking_metrics(ranks,data.targets())[0]['ndcg@20'];assert abs(ndcg-c['selected_export']['validation_ndcg20'])<1e-12
    dump(out/'extraction_audit.json',dict(status='passed',ndcg20=ndcg,checkpoints=checks,features_and_preprocessing_replay=True,exact_validation_ranks=True,full_refit_holdout_score=None));del q,bag,rows,head,score,raw;gc.collect();torch.cuda.empty_cache()


def parent_teacher(data,c,parent,flat,full,meta):
    stats=stats_for(data,meta);served=descriptors(full_context(data));bag=[];outer=[];trainmask=None;outermask=None
    for seed in c['fit']['seeds']:
        ck=torch.load(parent/'full_heads'/f'seed{seed}.pt',map_location='cpu',weights_only=False)
        x,_,mask=pack(flat['features'],None,flat['groups'],int(flat['groups'].max()),ck['mean'],ck['std']);xo,_,om=pack(full['features'],None,full['groups'],int(full['groups'].max()),ck['mean'],ck['std'])
        cx=torch.as_tensor(np.clip((stats-ck['context_mean'])/ck['context_std'],-5,5),device='cuda');co=torch.as_tensor(np.clip((served-ck['context_mean'])/ck['context_std'],-5,5),device='cuda');m=MappedLinear(data.shape[0],'quadratic').cuda();m.load_state_dict(ck['state_dict']);m.eval()
        with torch.no_grad():bag.append(m(x,mask,torch.as_tensor(flat['users'],device='cuda'),cx).cpu().numpy());outer.append(m(xo,om,torch.arange(data.shape[0],device='cuda'),co).cpu().numpy())
        trainmask=mask.cpu().numpy();outermask=om.cpu().numpy();del m,x,xo;gc.collect();torch.cuda.empty_cache()
    t=np.mean(bag,0);o=np.mean(outer,0);head=np.full(data.shape,-1e6,np.float32);head[full['users'],full['items']]=o[outermask];np.testing.assert_allclose(head,np.load(parent/'head.npy'),atol=5e-6,rtol=1e-5);np.testing.assert_array_equal(topk(head,full_context(data).seen,np.ones(data.shape[1],bool)),topk(np.load(parent/'head.npy'),full_context(data).seen,np.ones(data.shape[1],bool)))
    for a,mask in [(t,trainmask),(o,outermask)]:a-=((a*mask).sum(1)/mask.sum(1))[:,None]
    return t,o,trainmask,outermask


def make_row(ctx,old,teacher_flat,truth):
    with torch.no_grad():raw=signals(torch.tensor(ctx.x,device='cuda',dtype=torch.float64),torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64))
    known=np.zeros(ctx.x.shape,bool);known[old['users'],old['items']]=True;pool,union=candidate_pools(raw,known,~ctx.seen&ctx.active[None],ctx.x.sum(0));us,it=np.nonzero(union);f,names=features(ctx,raw,us,it);teacher=np.zeros(ctx.x.shape,np.float32);teacher[old['users'],old['items']]=teacher_flat
    assert not (union&ctx.seen).any() and not (truth&ctx.seen).any();assert ((pool&~known).sum(1)<=100).all()
    return dict(features=f,old=known[us,it],truth=truth[us,it].astype(np.float32),teacher=teacher[us,it],pop=ctx.x.sum(0)[it],users=us,items=it,groups=union.sum(1),pool=pool[us,it],context=descriptors(ctx)),raw,names


def build_full(data,c,out):
    cache=Path(c['historical_features']);meta=json.loads((cache/'features.json').read_text());parent=Path(c['parent_full']);oldcache=Path(c['parent_feature_cache']);full=arrays(oldcache/'full_features.npz');flat=historical(data,cache);saved=arrays(oldcache/'training_features.npz')
    for k in ['groups','labels','users','counts']:np.testing.assert_array_equal(flat[k],saved[k])
    flat['features']=saved['features'];assert flat['features'].shape[1]==48 and len(flat['users'])==3660
    t,o,tm,om=parent_teacher(data,c,parent,flat,full,meta);rows=[];proof=[];nu=data.shape[0]
    for fi,e in enumerate(meta['checks']):
        ctx=context(data,data.train_rows,data.valid_rows) if e['fold']=='outer' else inner_context(data,e['fraction']);old=arrays(cache/(e['fold']+'.npz'));truth=np.zeros(data.shape,bool);target_rows=[]
        for u,h in enumerate(ctx.histories):
            ix=ctx.data.valid_rows[data.users[ctx.data.valid_rows]==u]
            if e['fold']!='outer':ix=ix[:int(np.ceil(len(h)*.25))]
            truth[u,data.items[ix]]=True;target_rows.extend(ix)
        if e['fold']!='outer':np.testing.assert_array_equal(truth[old['users'],old['items']],old['labels'])
        assert not np.intersect1d(ctx.data.train_rows,target_rows).size
        r,raw,names=make_row(ctx,old,t[fi*nu:(fi+1)*nu][tm[fi*nu:(fi+1)*nu]],truth);rows.append(r);np.savez_compressed(out/(e['fold']+'_rows.npz'),**r);np.savez_compressed(out/(e['fold']+'_signals.npz'),**raw)
        proof.append(dict(fold=e['fold'],fit_rows=len(ctx.data.train_rows),target_rows=len(target_rows),overlap=0));print('FULL_FEATURES',proof[-1],flush=True);del raw;gc.collect();torch.cuda.empty_cache()
    ctx=full_context(data);outer,raw,names=make_row(ctx,full,o[om],np.zeros(data.shape,bool));np.savez_compressed(out/'serving_rows.npz',**outer);np.savez_compressed(out/'serving_signals.npz',**raw);del raw,flat,saved,t,o;gc.collect();torch.cuda.empty_cache()
    raw=np.concatenate([r['features'] for r in rows]);mean=raw.mean(0);std=raw.std(0).clip(.001);stats=np.concatenate([r['context'] for r in rows]);cm=stats.mean(0);cs=stats.std(0).clip(.001);a=pack_rows(rows,mean,std,cm,cs);b=pack_rows([outer],mean,std,cm,cs)
    xx=a['x'][a['old']].double().cuda();z=torch.cat([torch.ones(len(xx),1,device='cuda',dtype=torch.float64),xx,xx.square().clamp_max(16)/4],1);y=a['teacher'][a['old']].double().cuda();w=torch.linalg.solve(z.T@z+torch.eye(z.shape[1],device='cuda',dtype=z.dtype),z.T@y).float().cpu()
    pc=json.loads((parent/'manifest.json').read_text())['config'];eligible=~ctx.seen&ctx.active[None];shared=.9*transform(np.load(pc['v24_scores']),eligible,'rrf')+.1*transform(np.load(pc['residual_scores']),eligible,'rrf');base=transform(shared,eligible,'rrf');prior=.6*base+.4*transform(np.load(parent/'head.npy'),eligible,'rrf');np.testing.assert_array_equal(prior,np.load(parent/'scores.npy'))
    q=dict(train=a,outer=b,init=w,mean=mean,std=std,context_mean=cm,context_std=cs,shape=data.shape,fit_matrix=ctx.x,base=base,feature_names=names,folds=proof);torch.save(q,out/'prepared.pt');dump(out/'preparation.json',dict(status='passed',fit_interactions=len(data.users),historical_queries=len(a['users']),folds=proof,feature_names=names,prior_v41_scores_exact=True));return q


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=False);out=a.out;c=json.loads(a.config.read_text());data=load_data('../data');parent=Path(c['parent_full']);pm=json.loads((parent/'manifest.json').read_text());assert pm['data_hashes']==data.hashes and pm['fit_interactions']==len(data.users)==80621
    for name in ['full_audit.json','independent_replay_audit.json']:assert json.loads((parent/name).read_text())['status']=='passed'
    inputs=[a.config,Path(c['validation_input_seal']),Path(c['validation_predictions']),Path(c['historical_features'])/'features.json',parent/'manifest.json',parent/'input_hashes.json',parent/'head.npy',parent/'scores.npy']
    for seal in [c['validation_input_seal'],parent/'input_hashes.json']:
        for path,expected in json.loads(Path(seal).read_text()).items():assert sha256(path)==expected;inputs.append(Path(path))
    for r in pm['rankers']:assert sha256(r['checkpoint'])==r['checkpoint_sha256'];inputs.append(Path(r['checkpoint']))
    assert sha256(parent/'scores.npy')==pm['root_scores_sha256']
    inputs+=list(Path(c['validation_heads']).glob('*.pt'))+list(Path(c['validation_raw_rows']).glob('*_rows.npz'))+list(Path(c['validation_raw_rows']).glob('*_signals.npz'))
    validation(data,c,out)
    q=to_device(build_full(data,c,out));bag=[];checks=[];folder=out/'full_heads';folder.mkdir()
    for seed in c['fit']['seeds']:
        packed,state,loss=fit(q,seed,c['fit']['epochs']);path=folder/f'seed{seed}.pt';torch.save(state,path);m=Student(data.shape[0],q['init']);m.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));np.testing.assert_array_equal(infer(m,q['outer']),packed);bag.append(packed);checks.append(dict(seed=seed,loss=loss,checkpoint_prediction_exact=True));print('FULL_SEED',checks[-1],flush=True)
    ctx=full_context(data);head=dense(np.mean(bag,0),q['outer'],data.shape);score=.6*q['base']+.4*transform(head,~ctx.seen&ctx.active[None],'rrf');np.save(out/'head.npy',head);np.save(out/'scores.npy',score);csv_checks=write_submission(out/'recommendations.csv',data,topk(score,ctx.seen,ctx.active),ctx.seen)
    masked=np.where(~ctx.seen&ctx.active[None],score,-np.inf);ranks=np.argsort(-masked,axis=1,kind='stable')[:,:20];write_submission(out/'replay.csv',data,ranks,ctx.seen);assert sha256(out/'replay.csv')==sha256(out/'recommendations.csv')
    dump(out/'input_hashes.json',{str(path.resolve()):sha256(path) for path in inputs});source=Path(__file__).resolve().parents[1];selected=c['selected_export'];manifest=dict(run_id=out.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),stage_sources=[dict(source_root=pm['source_root'],source_sha256=pm['source_sha256'])],data_hashes=data.hashes,fit_interactions=len(data.users),historical_queries=len(q['train']['users']),selected_validation_ndcg20=selected['validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),selected_export=selected,config=c,root_scores=str((out/'scores.npy').resolve()),root_scores_sha256=sha256(out/'scores.npy'),rankers=[dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)) for path in folder.glob('*.pt')],submissions={'hybrid_ensemble':dict(path=str((out/'recommendations.csv').resolve()),sha256=sha256(out/'recommendations.csv'),parameters=dict(keyword=selected['keyword']),checks=csv_checks)})
    dump(out/'manifest.json',manifest);dump(out/'full_audit.json',dict(status='passed',fit_interactions=len(data.users),historical_queries=len(q['train']['users']),checks=csv_checks,checkpoint_checks=checks,csv_replay_exact=True,validation_ndcg20=None));dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID']));print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
