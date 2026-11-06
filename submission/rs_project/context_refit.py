"""Fixed full-data refit/export of the selected contextual and field-FM ensembles.

Selected validation scores belong only to the separate 64246-row checkpoints.
Final fitting uses all80621provided interactions; there is no final holdout score.
"""
import argparse, gc, hashlib, json, os, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_data, sha256
from .rerank import context, inner_context
from .submission_bases import full_context
from .ensemble import transform
from .evaluation import topk, write_submission, ranking_metrics
from .future_linear_fit import fit_teacher, views
from .shared_residual import fit, teacher_context, svd_init, predict, ResidualContext
from .context_models import ContextLinear, FactorizationRanker, independent_loss, descriptors, loss_fn
from .personal_rating_refit import arrays, historical, prepare, score_matrix, source_hashes
from .neural_ranker import pack
from .io_utils import dump

def stats_for(data,meta):
    return np.concatenate([descriptors(context(data,data.train_rows,[]) if e['fold']=='outer' else inner_context(data,e['fraction'])) for e in meta['checks']])

def select_columns(names):
    return [j for j,n in enumerate(names) if n=='log_pop' or n.startswith(('stack_','future_linear_','shared_residual_'))]

def linear_prediction(model,q,co,shape,full):
    with torch.no_grad():
        values=model(q['outer'],q['outer_mask'],torch.arange(shape[0],device='cuda'),co).cpu().numpy()
    return score_matrix(values,full,q['outer_mask'],shape)

def fm_prediction(model,q,co,shape,full):
    x=torch.cat((q['outer'],co[:,None].expand(-1,q['outer'].shape[1],-1)),-1)
    with torch.no_grad():
        values=torch.cat([model(x[j:j+32],q['outer_mask'][j:j+32]) for j in range(0,len(x),32)]).cpu().numpy()
    return score_matrix(values,full,q['outer_mask'],shape)

def heads(data,flat,full,stats,served,c,out):
    q=prepare(flat,full)
    cm=stats.mean(0);cs=stats.std(0).clip(.001)
    cx=torch.as_tensor(np.clip((stats-cm)/cs,-5,5),device='cuda')
    co=torch.as_tensor(np.clip((served-cm)/cs,-5,5),device='cuda')
    torch.manual_seed(2020)
    m=ContextLinear(data.shape[0],36,14,True).cuda()
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    users=torch.as_tensor(flat['users'],device='cuda')
    for ep in range(1,101):
        z=m(q['train'],q['mask'],users,cx)
        loss=loss_fn(z,q['truth'],q['mask'],None,0.,'list_ce')+m.penalty(dict(user_penalty=10.,context_penalty=1.))
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    score=linear_prediction(m,q,co,data.shape,full)
    torch.save(dict(state_dict=m.cpu().state_dict(),mean=q['mean'],std=q['std'],context_mean=cm,context_std=cs,epochs=100),out/'context.pt')
    np.save(out/'context.npy',score)
    del m,opt;torch.cuda.empty_cache()
    selected=torch.load(c['fm_checkpoint'],map_location='cpu',weights_only=False)
    conf=selected['config'];assert selected['best_epoch']==120
    torch.manual_seed(conf['seed']);rng=np.random.default_rng(conf['seed'])
    m=FactorizationRanker(50,selected['groups'],16,True).cuda()
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    x=torch.cat((q['train'],cx[:,None].expand(-1,q['train'].shape[1],-1)),-1).contiguous()
    for ep in range(1,121):
        order=rng.permutation(len(x))
        for start in range(0,len(order),256):
            ix=torch.as_tensor(order[start:start+256],device='cuda')
            loss=independent_loss(m(x[ix],q['mask'][ix]),q['truth'][ix],q['mask'][ix])+.001*m.linear.square().sum()+.01*m.factors.square().sum()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
    score=fm_prediction(m,q,co,data.shape,full)
    torch.save(dict(state_dict=m.cpu().state_dict(),mean=q['mean'],std=q['std'],context_mean=cm,context_std=cs,groups=selected['groups'],epochs=120),out/'field_fm.pt')
    np.save(out/'field_fm.npy',score)
    del m,opt,q,x;gc.collect();torch.cuda.empty_cache()

def extraction_audit(data,c,out):
    root=Path(c['historical_features'])
    meta=json.loads((root/'features.json').read_text())
    full=arrays(root/'outer.npz')
    cols=select_columns(meta['feature_names'])
    full['features']=full['features'][:,cols]
    ctx=context(data,data.train_rows,data.valid_rows)
    reports=[]
    for name,ckpath,reference in [('context',c['context_checkpoint'],c['context_validation']),('field_fm',c['fm_checkpoint'],c['fm_validation'])]:
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        x,_,mask=pack(full['features'],None,full['groups'],int(full['groups'].max()),ck['mean'],ck['std'])
        q=dict(outer=x,outer_mask=mask)
        co=torch.as_tensor(np.clip((descriptors(ctx)-ck['context_mean'])/ck['context_std'],-5,5),device='cuda')
        if name=='context':
            m=ContextLinear(data.shape[0],36,14,True).cuda()
            m.load_state_dict(ck['state_dict']);score=linear_prediction(m,q,co,data.shape,full)
        else:
            m=FactorizationRanker(50,ck['groups'],16,True).cuda()
            m.load_state_dict(ck['state_dict']);score=fm_prediction(m,q,co,data.shape,full)
        with np.load(reference) as f:
            np.testing.assert_allclose(score,f['scores'],atol=3e-5,rtol=3e-5)
            np.testing.assert_array_equal(topk(score,ctx.seen,ctx.active),f['rankings'])
        reports.append(dict(model=name,max_abs_error=float(np.abs(score-arrays(reference)['scores']).max()),exact_ranks=True,ndcg20=ranking_metrics(topk(score,ctx.seen,ctx.active),data.targets())[0]['ndcg@20']))
        del m,q,x;torch.cuda.empty_cache()
    # Original selected models are combined with exactly the deployed rounding order.
    eligible=~ctx.seen&ctx.active[None]
    shared=arrays(c['shared_validation'])['scores']
    linear=arrays(c['context_validation'])['scores']
    fm=arrays(c['fm_validation'])['scores']
    base=.6*transform(shared,eligible,'rrf')+.4*transform(linear,eligible,'rrf')
    field=.9*transform(base,eligible,'rrf')+.1*transform(fm,eligible,'rrf')
    for name,score,expected,path in [('context',base,.2667844703172247,c['base_validation']),('field_fm',field,.26691824267691727,c['best_validation'])]:
        reference=arrays(path)
        np.testing.assert_array_equal(score,reference['scores'])
        metric=ranking_metrics(topk(score,ctx.seen,ctx.active),data.targets())[0]['ndcg@20']
        assert abs(metric-expected)<1e-12
        reports.append(dict(ensemble=name,ndcg20=metric,exact_scores=True))
    dump(out/'extraction_audit.json',dict(status='passed',reports=reports))

def train(data,c,out):
    ctx=full_context(data)
    teacher_meta=json.loads(Path(c['teacher_metadata']).read_text())
    conf=teacher_meta['teacher_config'];assert teacher_meta['fixed_epochs']==110
    weight,active=fit_teacher(ctx,conf,110,2020)
    torch.save(dict(weight=weight,active=active,config=conf,epochs=110),out/'teacher.pt')
    t=teacher_context(ctx,out/'teacher.pt')
    init=svd_init(ctx.x[:,active],64);scores=[]
    for seed in [2020,2021,2022,2023]:
        model,history=fit(ctx,t,init,seed)
        score=predict(model,t['recent'],t['all_history'],t['base'],active,data.shape)
        scores.append(score)
        torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,epochs=15,active=active,teacher_sha256=sha256(out/'teacher.pt')),out/f'residual{seed}.pt')
        np.save(out/f'residual{seed}.npy',score);dump(out/f'residual{seed}_history.json',history)
        del model;torch.cuda.empty_cache()
        print('RESIDUAL',seed,flush=True)
    total=np.mean(scores,axis=0);np.save(out/'residual_mean.npy',total)
    v=views(ctx,weight,active,conf['half_life'],conf)
    full=arrays(Path(c['meta_full']))
    meta21=full['features'].copy();assert meta21.shape[1]==21
    added=[];names=[]
    eligible=~ctx.seen&ctx.active[None]
    def add(prefix,score):
        for suffix,value in [('raw',score),('z',transform(score,eligible,'zscore')),('rrf',transform(score,eligible,'rrf'))]:
            added.append(value[full['users'],full['items']]);names.append(prefix+'_'+suffix)
    for name,score in v.items():add('future_linear_'+name,score)
    add('shared_residual_total',total);add('shared_residual_delta',total-v['selected'])
    full['features']=np.concatenate((meta21,np.stack(added,axis=1)),axis=1)
    assert full['features'].shape[1]==36 and not ctx.seen[full['users'],full['items']].any()
    flat=historical(data,Path(c['historical_features']))
    selected_names=[flat['names'][j] for j in select_columns(flat['names'])]
    flat['features']=flat['features'][:,select_columns(flat['names'])]
    assert selected_names[21:]==names
    mt=arrays(Path(c['meta_training']))
    np.testing.assert_array_equal(mt['groups'],flat['groups'])
    np.testing.assert_array_equal(mt['labels'],flat['labels'])
    np.testing.assert_array_equal(mt['query_users'],flat['users'])
    assert len(flat['users'])==3660
    flat['features'][:,:21]=mt['features']
    flat['names']=selected_names
    np.savez_compressed(out/'full_features.npz',**full)
    np.savez_compressed(out/'training_features.npz',**{k:flat[k] for k in ['features','labels','groups','users','counts']})
    meta=json.loads((Path(c['historical_features'])/'features.json').read_text())
    stats=stats_for(data,meta);served=descriptors(ctx)
    np.savez_compressed(out/'context_features.npz',train=stats,full=served)
    del t,init,weight,scores,v;gc.collect();torch.cuda.empty_cache()
    heads(data,flat,full,stats,served,c,out)
    dump(out/'fit_details.json',dict(fit_interactions=len(data.users),historical_queries=len(flat['users']),feature_names=selected_names,former_validation_used_only_for_final_fit=True,validation_ndcg20=None))

def replay_export(data,c,out):
    ctx=full_context(data);eligible=~ctx.seen&ctx.active[None]
    full=arrays(out/'full_features.npz');served=arrays(out/'context_features.npz')['full']
    audited=[];replayed={}
    t=teacher_context(ctx,out/'teacher.pt')
    for seed in [2020,2021,2022,2023]:
        ck=torch.load(out/f'residual{seed}.pt',map_location='cpu',weights_only=False)
        m=ResidualContext(torch.zeros((len(t['active']),64),device='cuda'),data.shape[0],64,False,.2).cuda()
        m.load_state_dict(ck['state_dict'])
        score=predict(m,t['recent'],t['all_history'],t['base'],t['active'],data.shape)
        np.testing.assert_array_equal(score,np.load(out/f'residual{seed}.npy'))
        audited.append(dict(seed=seed,exact_checkpoint_scores=True))
        del m;torch.cuda.empty_cache()
    for name in ['context','field_fm']:
        ck=torch.load(out/(name+'.pt'),map_location='cpu',weights_only=False)
        x,_,mask=pack(full['features'],None,full['groups'],int(full['groups'].max()),ck['mean'],ck['std'])
        q=dict(outer=x,outer_mask=mask)
        co=torch.as_tensor(np.clip((served-ck['context_mean'])/ck['context_std'],-5,5),device='cuda')
        if name=='context':
            m=ContextLinear(data.shape[0],36,14,True).cuda();m.load_state_dict(ck['state_dict'])
            score=linear_prediction(m,q,co,data.shape,full)
        else:
            m=FactorizationRanker(50,ck['groups'],16,True).cuda();m.load_state_dict(ck['state_dict'])
            score=fm_prediction(m,q,co,data.shape,full)
        np.testing.assert_array_equal(score,np.load(out/(name+'.npy')))
        replayed[name]=score;audited.append(dict(model=name,exact_checkpoint_scores=True))
        del m;torch.cuda.empty_cache()
    v24=Path(c['v24_scores']);manifest=json.loads(v24.with_name('manifest.json').read_text())
    assert manifest['fit_interactions']==len(data.users) and manifest['data_hashes']==data.hashes
    assert sha256(v24)==manifest['root_scores_sha256']
    old=out/'v24_replay.csv';write_submission(old,data,topk(np.load(v24),ctx.seen,ctx.active),ctx.seen)
    assert sha256(old)==manifest['submissions']['hybrid_ensemble']['sha256']
    residual=np.mean([np.load(out/f'residual{s}.npy') for s in [2020,2021,2022,2023]],axis=0)
    np.testing.assert_array_equal(residual,np.load(out/'residual_mean.npy'))
    shared=.9*transform(np.load(v24),eligible,'rrf')+.1*transform(residual,eligible,'rrf')
    base=.6*transform(shared,eligible,'rrf')+.4*transform(replayed['context'],eligible,'rrf')
    fm=.9*transform(base,eligible,'rrf')+.1*transform(replayed['field_fm'],eligible,'rrf')
    source=Path(__file__).resolve().parents[1]
    manifests=[]
    for name,score,keyword,value in [('context',base,'Hybrid_ContextLinear_ResidualBag4',.2667844703172247),('field_fm',fm,'Hybrid_ContextLinear_FieldFM16',.26691824267691727)]:
        dest=out/name;dest.mkdir(exist_ok=False)
        np.save(dest/'scores.npy',score);csv=dest/'recommendations.csv'
        checks=write_submission(csv,data,topk(score,ctx.seen,ctx.active),ctx.seen)
        m=dict(run_id=out.name+'_'+name,status='complete',smoke=False,utc=datetime.now(timezone.utc).isoformat(),
               source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),
               data_hashes=data.hashes,fit_interactions=len(data.users),selected_validation_ndcg20=value,validation_ndcg20=None,
               root_scores=str((dest/'scores.npy').resolve()),root_scores_sha256=sha256(dest/'scores.npy'),config=c,
               quota_utc_date=str(datetime.now(timezone.utc).date()),
               rankers=[dict(checkpoint=str(p.resolve()),checkpoint_sha256=sha256(p)) for p in out.glob('*.pt')],
               submissions={'hybrid_ensemble':dict(path=str(csv.resolve()),sha256=sha256(csv),parameters=dict(keyword=keyword),checks=checks)})
        dump(dest/'manifest.json',m);manifests.append(str((dest/'manifest.json').resolve()))
    assert sha256(out/'context'/'recommendations.csv')!=sha256(out/'field_fm'/'recommendations.csv')
    dump(out/'full_audit.json',dict(status='passed',checkpoint_checks=audited,previous_v24_csv_exact=True,manifests=manifests,fit_interactions=len(data.users),validation_ndcg20=None))
    return manifests

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False)
    c=json.loads(a.config.read_text());data=load_data('../data')
    with threadpool_limits(limits=2):
        extraction_audit(data,c,a.out)
        train(data,c,a.out)
        manifests=replay_export(data,c,a.out)
    dump(a.out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],manifests=manifests,validation_ndcg20=None))
    print('COMPLETE',json.dumps(manifests),flush=True)
if __name__=='__main__':main()
