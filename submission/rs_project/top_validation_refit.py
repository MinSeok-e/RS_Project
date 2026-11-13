"""Reproduce four selected validation models and refit their fixed recipes on all rows."""
import argparse, gc, json, os, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from .data import load_data, sha256
from .rerank import context, inner_context
from .submission_bases import full_context
from .common import weighted_history
from .context_models import descriptors
from .context_refit import stats_for
from .personal_rating_refit import arrays, historical, prepare, source_hashes
from .ensemble import transform
from .evaluation import topk, ranking_metrics, write_submission
from .io_utils import dump
from .top_validation_models import SUPERVISION, fit_bag, rare_pool
from .rare_candidate import signals, pack_rows, to_device, fit, infer, dense, Student


def cpu(q):
    if isinstance(q, torch.Tensor): return q.detach().cpu()
    if isinstance(q, dict): return {k:cpu(v) for k,v in q.items()}
    return q


def head_inputs(data, c, full):
    cache=Path(c['historical_features']); meta=json.loads((cache/'features.json').read_text())
    flat=historical(data,cache,include_last=full)
    ctx=full_context(data) if full else context(data,data.train_rows,data.valid_rows)
    outer=arrays(Path(c['full_feature_cache'])/'full_features.npz' if full else cache/'outer.npz')
    if full:
        old=arrays(Path(c['full_feature_cache'])/'training_features.npz')
        for key in ['groups','labels','users','counts']:np.testing.assert_array_equal(old[key],flat[key])
        flat['features']=old['features']
    q=prepare(flat,outer); stats=stats_for(data,meta)[:len(flat['users'])]
    cm,cs=stats.mean(0),stats.std(0).clip(.001)
    q.update(context=torch.as_tensor(np.clip((stats-cm)/cs,-5,5),device='cuda'),
             outer_context=torch.as_tensor(np.clip((descriptors(ctx)-cm)/cs,-5,5),device='cuda'),
             users=torch.as_tensor(flat['users'],device='cuda'),shape=data.shape,
             outer_users=outer['users'],outer_items=outer['items'],context_mean=cm,context_std=cs,
             fold_index=torch.arange(len(flat['users']),device='cuda')//data.shape[0])
    q['later']=torch.zeros_like(q['truth']); offset=0
    for entry in flat['checks']:
        row=arrays(entry['path']); n=data.shape[0]; mask=q['mask'][offset:offset+n]
        labels=q['truth'][offset:offset+n][mask].bool().cpu().numpy()
        known=ctx.seen[row['users'],row['items']] & ~labels
        q['later'][offset:offset+n][mask]=torch.as_tensor(known,device='cuda',dtype=torch.float32)
        offset+=n
    assert not (q['later'].bool() & q['truth'].bool()).any()
    eligible=~ctx.seen & ctx.active[None]
    pc=json.loads((Path(c['parent_full'])/'manifest.json').read_text())['config']
    if full:
        shared=.9*transform(np.load(pc['v24_scores']),eligible,'rrf')+.1*transform(np.load(pc['residual_scores']),eligible,'rrf')
        q['base']=transform(shared,eligible,'rrf')
    else:
        q['base']=transform(arrays(pc['validation_shared'])['scores'],eligible,'rrf')
        old=torch.load('report/round44/prepared.pt',map_location='cpu',weights_only=False)
        for key in ['train','truth','mask','users','context','outer','outer_mask','outer_context','fold_index','idcg']:
            torch.testing.assert_close(q[key].cpu(),old[key],atol=0,rtol=0)
        np.testing.assert_array_equal(q['base'],old['base'])
        extra=torch.load('report/round51/extra.pt',map_location='cpu',weights_only=False)
        assert extra['parent_sha256']==sha256('report/round44/prepared.pt')
        torch.testing.assert_close(q['later'].cpu(),extra['later'],atol=0,rtol=0)
    assert not ctx.seen[outer['users'],outer['items']].any()
    return q,ctx


def rare_inputs(data,c,full,kind):
    root=Path(c['rare_parent_full']) if full else Path('report/round48')
    q=torch.load(root/'prepared.pt',map_location='cpu',weights_only=False)
    meta=json.loads((Path(c['historical_features'])/'features.json').read_text())
    entries=meta['checks'] + ([dict(fold='serving')] if full else [])
    rows=[]; poolindex={'neighbor_tail_expansion':1,'graph_tail_expansion':2}[kind]
    for e in entries:
        name=e['fold'];r=arrays(root/(name+'_rows.npz'))
        ctx=full_context(data) if name=='serving' else (context(data,data.train_rows,[]) if name=='outer' else inner_context(data,e['fraction']))
        old=np.zeros(data.shape,bool);old[r['users'],r['items']]=r['old']
        with torch.no_grad():
            raw=signals(torch.tensor(ctx.x,device='cuda',dtype=torch.float64),torch.tensor(weighted_history(ctx,half_life=20),device='cuda',dtype=torch.float64))
        for key,value in arrays(root/(name+'_signals.npz')).items():np.testing.assert_allclose(raw[key],value,atol=1e-10,rtol=1e-10)
        pool=rare_pool(raw,old,~ctx.seen & ctx.active[None],ctx.x.sum(0),kind)
        union=np.zeros(data.shape,bool);union[r['users'],r['items']]=True
        assert not (pool & ~union).any() and not (pool & ctx.seen).any()
        r['pool']=pool[r['users'],r['items']]
        if not full:np.testing.assert_array_equal(r['pool'],r['pools'][poolindex])
        rows.append(r)
        del raw
    for name,rr in [('train',rows[:-1]),('outer',rows[-1:])]:
        packed=pack_rows(rr,q['mean'],q['std'],q['context_mean'],q['context_std'])
        for key,value in packed.items():
            if key!='pool':torch.testing.assert_close(value,q[name][key],atol=0,rtol=0)
            elif not full:torch.testing.assert_close(value,q[name]['pools'][poolindex],atol=0,rtol=0)
        q[name]=packed
    return q


def rare_bag(q,c,kind,out,reference=None):
    out.mkdir();bag=[];checks=[]
    for seed in c['fit']['seeds']:
        pred,state,loss=fit(q,seed,c['rare_epochs']);torch.save(state,out/f'seed{seed}.pt')
        check=dict(seed=seed,loss=loss)
        if reference:
            old=torch.load(reference/f'seed{seed}.pt',map_location='cpu',weights_only=True)
            for key,value in state.items():torch.testing.assert_close(value,old[key],atol=1e-6,rtol=1e-5)
            check['reference_max_weight_error']=max(float((value-old[key]).abs().max()) for key,value in state.items())
        m=Student(q['shape'][0],q['init']);m.load_state_dict(torch.load(out/f'seed{seed}.pt',map_location='cuda',weights_only=True))
        np.testing.assert_array_equal(infer(m,q['outer']),pred)
        check['checkpoint_prediction_exact']=True;checks.append(check);bag.append(pred)
        print('RARE',kind,check,flush=True)
    return dense(np.mean(bag,0),q['outer'],q['shape']),checks


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=json.loads(a.config.read_text());out=a.out;out.mkdir(parents=True,exist_ok=False);data=load_data('../data');source=Path(__file__).resolve().parents[1]
    parents=[];inputs=[a.config,Path('report/round44/prepared.pt'),Path('report/round51/extra.pt')]
    for parent in [Path(c['parent_full']),Path(c['rare_parent_full'])]:
        m=json.loads((parent/'manifest.json').read_text());assert m['data_hashes']==data.hashes and m['fit_interactions']==len(data.users)==80621
        audit=json.loads((parent/'independent_replay_audit.json').read_text());assert audit['status']=='passed'
        for path,h in {**json.loads((parent/'input_hashes.json').read_text()),**audit.get('artifacts',{})}.items():assert sha256(path)==h
        for name,h in m['source_sha256'].items():assert sha256(Path(m['source_root'])/name)==h
        parents.append(m);inputs.extend([parent/'manifest.json',parent/'input_hashes.json',parent/'independent_replay_audit.json'])
    inputs+=list(Path(c['historical_features']).glob('*.npz'))
    inputs+=list(Path('report/round48').glob('*_rows.npz'))+list(Path('report/round48').glob('*_signals.npz'))+[Path('report/round48/prepared.pt')]
    for kind in SUPERVISION:inputs+=list((Path('report/round51')/kind).glob('*.pt'))
    for e in c['exports']:inputs.append(Path(e['reference']))
    sealed={str(path.resolve()):sha256(path) for path in inputs};dump(out/'input_hashes.json',sealed)
    validation={};full_scores={};allchecks={}
    for full in [False,True]:
        stage=out/('full' if full else 'validation');stage.mkdir();q,ctx=head_inputs(data,c,full);torch.save(cpu(q),stage/'head_inputs.pt')
        eligible=~ctx.seen & ctx.active[None];scores={};checks={}
        for kind in SUPERVISION+['macro_consistency']:
            ref=None if full else Path('report/round46' if kind=='macro_consistency' else 'report/round51')/kind
            head,checks[kind]=fit_bag(q,kind,c['fit'],stage/kind,ref);np.save(stage/kind/'head.npy',head)
            scores[kind]=.6*q['base']+.4*transform(head,eligible,'rrf')
            if not full:
                previous=arrays(ref/'predictions.npz');np.testing.assert_allclose(head,previous['scores'],atol=5e-6,rtol=1e-5)
                np.testing.assert_array_equal(topk(scores[kind],ctx.seen,ctx.active),previous['rankings'])
        anchor=np.load(Path(c['rare_parent_full'])/'scores.npy') if full else arrays('report/round48/ease_tail_expansion/predictions.npz')['blend']
        scores['supervision_consensus']=.5*anchor+.5*np.mean([scores[k] for k in SUPERVISION],axis=0)
        del q,head;gc.collect();torch.cuda.empty_cache()
        for kind in ['neighbor_tail_expansion','graph_tail_expansion']:
            q=rare_inputs(data,c,full,kind);torch.save(q,stage/(kind+'_inputs.pt'));q=to_device(q)
            head,checks[kind]=rare_bag(q,c,kind,stage/kind,None if full else Path('report/round48')/kind)
            np.save(stage/kind/'head.npy',head);scores[kind]=.6*q['base']+.4*transform(head,eligible,'rrf')
            if not full:np.testing.assert_allclose(head,arrays(Path('report/round48')/kind/'predictions.npz')['scores'],atol=5e-6,rtol=1e-5)
            del q,head;gc.collect();torch.cuda.empty_cache()
        for e in c['exports']:
            score=scores[e['method']];ranks=topk(score,ctx.seen,ctx.active)
            if not full:
                ref=arrays(e['reference']);np.testing.assert_array_equal(ranks,ref['rankings'])
                ndcg=ranking_metrics(ranks,data.targets())[0]['ndcg@20'];assert abs(ndcg-e['validation_ndcg20'])<1e-12
                validation[e['version']]=dict(ndcg20=ndcg,exact_validation_ranks=True)
                print('VALIDATION',e['version'],ndcg,flush=True)
            else:full_scores[e['version']]=score
        allchecks['full' if full else 'validation']=checks
        del scores;gc.collect();torch.cuda.empty_cache()
    dump(out/'extraction_audit.json',dict(status='passed',models=validation,checkpoints=allchecks['validation']))
    dump(out/'full_audit.json',dict(status='passed',fit_interactions=len(data.users),historical_queries=3660,checkpoints=allchecks['full'],validation_ndcg20=None))
    # Include every actual ranking checkpoint and shared input in all exported manifests.
    checkpoints=list((out/'full').glob('*/*.pt'))
    sealed.update({str(path.resolve()):sha256(path) for path in (out/'full').glob('*.pt')})
    dump(out/'input_hashes.json',sealed);ctx=full_context(data);manifests=[]
    for e in c['exports']:
        folder=out/e['version'];folder.mkdir();score=full_scores[e['version']];np.save(folder/'scores.npy',score)
        checks=write_submission(folder/'recommendations.csv',data,topk(score,ctx.seen,ctx.active),ctx.seen)
        manifest=dict(run_id=out.name+'_'+e['version'],status='complete',smoke=False,
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=source_hashes(source),
            stage_sources=[dict(source_root=m['source_root'],source_sha256=m['source_sha256']) for m in parents],data_hashes=data.hashes,
            fit_interactions=len(data.users),historical_queries=3660,selected_validation_ndcg20=e['validation_ndcg20'],validation_ndcg20=None,
            quota_utc_date=str(datetime.now(timezone.utc).date()),selected_export=e,config=c,batch_root=str(out.resolve()),
            root_scores=str((folder/'scores.npy').resolve()),root_scores_sha256=sha256(folder/'scores.npy'),
            rankers=[dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)) for path in checkpoints],
            submissions={'hybrid_ensemble':dict(path=str((folder/'recommendations.csv').resolve()),sha256=sha256(folder/'recommendations.csv'),parameters=dict(keyword=e['keyword']),checks=checks)})
        dump(folder/'manifest.json',manifest);manifests.append(str((folder/'manifest.json').resolve()))
    for path,h in sealed.items():assert sha256(path)==h
    dump(out/'complete.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],manifests=manifests,validation_ndcg20=None))
    print('COMPLETE',json.dumps(manifests),flush=True)

if __name__=='__main__':main()
