"""Fixed confirmed median, rare Bayes, and chronological-trajectory submission.
Full refits are never evaluated on the former local validation labels.
"""
import argparse,gc,json,os,pickle,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,torch
from .data import load_data,sha256
from .rerank import context
from . import confirmed_cf as cf
from .confirmed_trajectory import lag_features,digest
from . import confirmed_neural as neural
from . import confirmed_bayes as bayes
from .evaluation import topk,ranking_metrics,write_submission
ROOT=Path('report/submit93_confirmed_median')
TOP=Path('report/submit_top3_20261203')
OUT=Path('results/confirmed_median_20261204_v93')

def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def setup():
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def protocol():
    p=json.loads(Path('submission/configs/v93.json').read_text());a=json.loads((ROOT/'preflight.json').read_text());assert a['status']=='passed' and sha256(ROOT/'protocol.json')==a['protocol_sha256']
    for f,h in json.loads(Path('submission/configs/v93_sources.json').read_text()).items():assert sha256(f)==h
    assert sha256(TOP/'full/features132.npz')==a['full_feature_sha256'];assert sha256(ROOT/'full_context.npz')==a['context_sha256'];return p,a

def trajectory(ctx,users,items,folder,prior=None):
    columns=[];current=None;hashes={};checks=[]
    for ratio in [1.,.6,.8]:
        if ratio==1.:cut=ctx
        else:
            rows=[]
            for u in range(610):
                rr=ctx.data.train_rows[ctx.data.users[ctx.data.train_rows]==u];rows.extend(rr[:max(2,min(len(rr),int(len(rr)*ratio)))])
            rows=np.asarray(rows,np.int64);assert np.isin(rows,ctx.data.train_rows).all();cut=context(ctx.data,rows,[])
        if prior is not None:path=Path(prior['current'] if ratio==1 else prior[f'lag{round(ratio*100)}'])
        else:
            path=folder/f'cf{round(ratio*100)}.pt';state=cf.fit(cut);torch.save(state,path);del state
        state=torch.load(path,map_location='cpu',weights_only=False);scores=cf.infer(state,cut);v,names=lag_features(cut,scores,users,items);del state,scores;gc.collect();torch.cuda.empty_cache();state=torch.load(path,map_location='cpu',weights_only=False);scores=cf.infer(state,cut);replay,_=lag_features(cut,scores,users,items);np.testing.assert_array_equal(v,replay);del state,scores,replay;gc.collect();torch.cuda.empty_cache()
        if ratio==1.:current=v;columns.append(v)
        else:columns.extend([v,current[:,:17]-v[:,:17]])
        hashes[str(path)]=sha256(path);checks.append(dict(ratio=ratio,rows=len(cut.data.train_rows),rows_sha256=digest(cut.data.train_rows),checkpoint_exact=True));print('TRAJECTORY',str(folder),ratio,flush=True)
    x=np.column_stack(columns);assert x.shape==(len(users),94) and np.isfinite(x).all();return x,hashes,checks

def trajectories():
    start=time.monotonic();p,a=protocol();d=load_data('../data');folder=ROOT/'trajectory';folder.mkdir(exist_ok=False);old=np.load('report/round976/outer/features.npz');r=json.loads(Path('report/round976/outer/results.json').read_text())
    for f,h in r['checkpoint_hashes'].items():assert sha256(f)==h
    prior=dict(current='report/round570/full/outer/models.pt',lag60='report/round965/full/outer/lag60.pt',lag80='report/round965/full/outer/lag80.pt');control,_,_=trajectory(context(d,d.train_rows,[]),old['users'],old['items'],folder,prior);np.testing.assert_array_equal(control,old['x']);del control,old;gc.collect()
    z=np.load(TOP/'full/features132.npz');rows=np.lexsort((d.times,d.users));assert len(rows)==80621;full=context(d,rows,[]);us,it=z['outer_users'],z['outer_items'];assert not full.seen[us,it].any() and full.active[it].all();x,hashes,checks=trajectory(full,us,it,folder);np.savez_compressed(folder/'features.npz',x=x,users=us,items=it);np.testing.assert_array_equal(x,np.load(folder/'features.npz')['x']);dump(folder/'complete.json',dict(status='passed',validation_features_exact=True,full_fit_interactions=80621,checkpoint_exact=True,checkpoint_sha256=hashes,checks=checks,feature_sha256=sha256(folder/'features.npz'),source_sha256=sha256(__file__),seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated()))

def arrays(stage,with_trajectory):
    p,a=protocol();d=load_data('../data');full=stage=='full';z=dict(np.load(TOP/'full/features132.npz' if full else 'report/round668/features.npz'));g,y=z['groups'],z['y'];raw=np.ascontiguousarray(z.pop('x')[:,60:132]);query=np.ascontiguousarray(z.pop('outer_x')[:,60:132]);ct=np.load(ROOT/'full_context.npz' if full else 'report/round739/full/joint72_allqueries/context.npz');support=ct['rows'];np.testing.assert_array_equal(raw[support],ct['x']);np.testing.assert_array_equal(y[support],ct['y']);discount=np.r_[0,np.cumsum(1/np.log2(np.arange(2,22)))];length=np.bincount(d.users[d.train_rows],minlength=610);starts=np.stack([np.maximum(2,np.minimum(length-1,(length*f).astype(int))) for f in [.4,.5,.6,.7,.8]]);counts=np.minimum(length[None]-starts,np.ceil(starts*.25).astype(int))
    if full:counts=np.vstack([counts,np.bincount(d.users,minlength=610)-length])
    ideal=discount[np.minimum(counts.reshape(-1),20)];nq=3660 if full else 3050;pos=np.bincount(g,weights=y,minlength=nq);neg=np.bincount(g,minlength=nq)-pos;rows=np.flatnonzero((pos[g]>0)&(neg[g]>0));gg=g[rows];weights=np.where(y[rows]>0,1/ideal[gg],7*pos[gg]/(neg[gg]*ideal[gg]));cw=pos[g[support]]/ideal[g[support]];assert (cw>0).all();hashes={}
    if with_trajectory:
        parts=[]
        for j,label in enumerate(['inner40','inner50','inner60','inner70','inner80']+(['outer'] if full else [])):
            folder=Path('report/round976')/label;r=json.loads((folder/'results.json').read_text());f=folder/'features.npz';assert r['status']=='passed' and sha256(f)==r['feature_sha256'];v=np.load(f);ix=np.flatnonzero(g//610==j);assert len(v['x'])==len(ix);np.testing.assert_array_equal(v['users'],g[ix]%610);parts.append(v['x']);hashes[str(f)]=sha256(f)
        added=np.concatenate(parts);del parts;raw=np.column_stack([raw,added]);del added;f=ROOT/'trajectory/features.npz' if full else Path('report/round976/outer/features.npz');v=np.load(f);np.testing.assert_array_equal(v['users'],z['outer_users']);np.testing.assert_array_equal(v['items'],z['outer_items']);query=np.column_stack([query,v['x']]);hashes[str(f)]=sha256(f);assert raw.shape[1]==query.shape[1]==166
    gc.collect();return d,z,raw,query,rows,weights,support,cw,hashes

def fit_bayes():
    start=time.monotonic();p,a=protocol();folder=ROOT/'bayes';folder.mkdir(exist_ok=False);records={};c=dict(name='class_tree8',kind='class_tree',bins=8)
    for stage in ['validation','full']:
        d,z,raw,query,rows,w,support,cw,hashes=arrays(stage,False);m=bayes.model(bayes.statistics(raw[rows],z['y'][rows],w,raw[support],z['y'][support],cw,c),100.);v=bayes.predict(m,query);path=folder/(stage+'.pkl');path.write_bytes(pickle.dumps(m));replay=bayes.predict(pickle.loads(path.read_bytes()),query);np.testing.assert_array_equal(v,replay)
        if stage=='validation':np.testing.assert_array_equal(v,np.load('report/round955/full/class_tree8/standalone.npz')['scores'][z['outer_users'],z['outer_items']])
        np.savez_compressed(folder/(stage+'.npz'),scores=v,users=z['outer_users'],items=z['outer_items']);records[stage]=dict(checkpoint=str(path),checkpoint_sha256=sha256(path),checkpoint_exact=True,predictions_sha256=sha256(folder/(stage+'.npz')),rows=len(rows));print('BAYES',stage,len(rows),time.monotonic()-start,flush=True);del d,z,raw,query,m,v,replay;gc.collect()
    dump(folder/'complete.json',dict(status='passed',validation_retraining_predictions_exact=True,records=records,source_sha256=sha256(__file__),seconds=time.monotonic()-start))

def fit_mlp():
    start=time.monotonic();p,a=protocol();folder=ROOT/'mlp';folder.mkdir(exist_ok=False);records={};original_prepare=neural.prepare
    for stage in ['validation','full']:
        d,z,raw,query,rows,w,support,cw,hashes=arrays(stage,True);pp=original_prepare(raw[support]);neural.prepare=lambda x:pp;trainraw=np.ascontiguousarray(raw[rows]);del raw;gc.collect();vx=torch.from_numpy(neural.transform(pp,query)).cuda();values=[];paths={}
        for seed in p['seeds']:
            m,prep,record=neural.train(trainraw,z['y'][rows],w,p['mlp'],seed,p['epochs']);v=neural.predict(m,vx);path=folder/f'{stage}_seed{seed}.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},preprocessor=prep,config=p['mlp'],seed=seed,epochs=p['epochs'],inputs=hashes),path)
            if stage=='validation':
                old=torch.load(f'report/round977/full/trajectory166_mlp/seed{seed}.pt',map_location='cpu',weights_only=False)
                for key,value in m.state_dict().items():np.testing.assert_array_equal(value.detach().cpu().numpy(),old['state_dict'][key].numpy())
                expected=np.load('report/round977/full/trajectory166_mlp/seed_predictions.npz')['scores'][p['seeds'].index(seed)];np.testing.assert_array_equal(v,expected);del old,expected
            del m;gc.collect();torch.cuda.empty_cache();saved=torch.load(path,map_location='cpu',weights_only=False);replay=neural.Model(saved['config'],len(saved['preprocessor']['keep'])).cuda();replay.load_state_dict(saved['state_dict']);np.testing.assert_array_equal(v,neural.predict(replay,torch.from_numpy(neural.transform(saved['preprocessor'],query)).cuda()));del replay,saved;gc.collect();torch.cuda.empty_cache();values.append(v);paths[str(path)]=sha256(path);print('MLP',stage,seed,time.monotonic()-start,flush=True)
        np.savez_compressed(folder/(stage+'.npz'),scores=np.mean(values,0),seed_scores=np.stack(values),users=z['outer_users'],items=z['outer_items']);records[stage]=dict(checkpoint_sha256=paths,checkpoint_exact=True,features=hashes,rows=len(rows),predictions_sha256=sha256(folder/(stage+'.npz')));del trainraw,query,z,d,vx,values;gc.collect();torch.cuda.empty_cache()
    neural.prepare=original_prepare;dump(folder/'complete.json',dict(status='passed',all3_validation_weights_and_predictions_exact=True,records=records,source_sha256=sha256(__file__),seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated()))

def combine(base,parents,rare_values,trajectory_values,us,it,seen):
    s=base.copy();items=[it[us==u] for u in range(610)];rare=(seen.sum(0)>0)&(seen.sum(0)<=5);pool=np.zeros_like(seen);pool[us,it]=True;mask=pool&rare[None];median=base.copy()
    for u,ii in enumerate(items):
        assert (np.diff(ii)>0).all();v=np.median(np.stack([x[u,ii] for x in parents]),0);order=np.argsort(-v,kind='stable');median[u,ii[order]]=np.sort(base[u,ii])[::-1]
    s=median.copy();h=np.full(base.shape,-1e6);h[us,it]=rare_values
    for u in range(610):
        ii=np.flatnonzero(mask[u]);order=np.argsort(-h[u,ii],kind='stable');s[u,ii[order]]=np.sort(median[u,ii])[::-1]
    np.testing.assert_array_equal(s[~mask],median[~mask]);before=topk(median,seen,seen.any(0));after=topk(s,seen,seen.any(0));slots=rare[before];np.testing.assert_array_equal(rare[after],slots);np.testing.assert_array_equal(after[~slots],before[~slots]);rare_stage=s.copy();h[us,it]=trajectory_values
    def norm(v):return (v-v.mean())/max(float(v.std()),1e-8)
    for u,ii in enumerate(items):
        v=.9*norm(s[u,ii])+.1*norm(h[u,ii]);order=np.argsort(-v,kind='stable');s[u,ii[order]]=np.sort(s[u,ii])[::-1];np.testing.assert_array_equal(np.sort(s[u,ii]),np.sort(base[u,ii]))
    np.testing.assert_array_equal(s[~pool],base[~pool]);return s,median,rare_stage

def export():
    start=time.monotonic();p,a=protocol();OUT.mkdir(exist_ok=False);d=load_data('../data');inputs={};newck=[]
    for name in ['trajectory','bayes','mlp']:
        r=json.loads((ROOT/name/'complete.json').read_text());assert r['status']=='passed';inputs[str(ROOT/name/'complete.json')]=sha256(ROOT/name/'complete.json')
        checkpoints=r.get('checkpoint_sha256',{})
        for rr in r.get('records',{}).values():
            if 'checkpoint' in rr:checkpoints[rr['checkpoint']]=rr['checkpoint_sha256']
            else:checkpoints.update(rr['checkpoint_sha256'])
        for f,h in checkpoints.items():assert sha256(f)==h;newck.append(dict(checkpoint=str(Path(f).resolve()),checkpoint_sha256=h))
    manifests=[json.loads(Path(f'results/top3_20261203_v{v}/manifest.json').read_text()) for v in [90,91,92]]
    for stage in ['validation','full']:
        full=stage=='full';f=TOP/stage/'chain/round621.npz';ca=json.loads((f.parent/'complete.json').read_text());assert sha256(f)==ca['artifacts'][str(f)];base=np.load(f)['scores'];parents=[]
        for version,old in zip([90,91,92],[727,670,685]):
            folder=Path(f'results/top3_20261203_v{version}');audit=json.loads((folder/'independent_replay_audit.json').read_text());pp=folder/('scores.npy' if full else 'validation.npz');assert sha256(pp)==audit['artifacts'][str(pp.resolve())];parents.append(np.load(pp) if full else np.load(pp)['scores']);inputs[str(pp)]=sha256(pp)
        h=np.load(ROOT/'bayes'/(stage+'.npz'));n=np.load(ROOT/'mlp'/(stage+'.npz'));us,it=h['users'],h['items'];np.testing.assert_array_equal(us,n['users']);np.testing.assert_array_equal(it,n['items']);seen=d.matrix(np.arange(len(d.users)) if full else d.train_rows,dtype=bool);s,median,rare=combine(base,parents,h['scores'],n['scores'],us,it,seen);replay=combine(base,parents,h['scores'],n['scores'],us,it,seen)[0];np.testing.assert_array_equal(s,replay);rank=topk(s,seen,seen.any(0));eligible=~seen&seen.any(0)[None];np.testing.assert_array_equal(rank,np.argsort(-np.where(eligible,s,-np.inf),axis=1,kind='stable')[:,:20])
        if not full:
            for score,path in [(median,'report/round899/median_score.npz'),(rare,'report/round959/median899__class_tree8.npz'),(s,'report/round979/predictions.npz')]:np.testing.assert_array_equal(score,np.load(path)['scores'])
            expected=np.load('report/round979/predictions.npz');np.testing.assert_array_equal(rank,expected['rankings']);m,_=ranking_metrics(rank,d.targets());assert abs(m['ndcg@20']-p['selected_validation_ndcg20'])<1e-14;np.savez_compressed(OUT/'validation.npz',scores=s,rankings=rank);dump(OUT/'extraction_audit.json',dict(status='passed',ndcg20=m['ndcg@20'],median_rare_final_scores_exact=True,all_validation_checkpoints_retrained_exact=True))
        else:
            np.save(OUT/'scores.npy',s);check=write_submission(OUT/'recommendations.csv',d,rank,seen);write_submission(OUT/'replay.csv',d,topk(np.load(OUT/'scores.npy'),seen,seen.any(0)),seen);assert sha256(OUT/'recommendations.csv')==sha256(OUT/'replay.csv');dump(OUT/'full_audit.json',dict(status='passed',fit_interactions=80621,historical_queries=3660,checkpoint_replay=True,csv=check,rare_top20_slots_preserved=True,no_independent_old_holdout_evaluation=True))
    rankers={r['checkpoint']:r for m in manifests for r in m['rankers']};rankers.update({r['checkpoint']:r for r in newck});source=Path.cwd();sources={str(Path(__file__).relative_to(source)):sha256(__file__),**a['inputs']};stages=[]
    for m in manifests:stages.extend([dict(source_root=m['source_root'],source_sha256=m['source_sha256']),*m['stage_sources']])
    m=dict(run_id=OUT.name,status='complete',smoke=False,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_root=str(source),source_sha256=sources,stage_sources=stages,rankers=list(rankers.values()),data_hashes=d.hashes,fit_interactions=80621,historical_queries=3660,selected_validation_ndcg20=p['selected_validation_ndcg20'],validation_ndcg20=None,quota_utc_date=str(datetime.now(timezone.utc).date()),config=p,root_scores=str((OUT/'scores.npy').resolve()),root_scores_sha256=sha256(OUT/'scores.npy'),submissions={'hybrid_ensemble':dict(path=str((OUT/'recommendations.csv').resolve()),sha256=sha256(OUT/'recommendations.csv'),parameters={'keyword':p['keyword']},checks=check)});dump(OUT/'manifest.json',m);dump(OUT/'input_hashes.json',inputs);dump(OUT/'independent_replay_audit.json',dict(status='passed',full_checkpoint_replay=True,validation_chain_exact=True,full_csv_replay_exact=True,artifacts={str(f.resolve()):sha256(f) for f in OUT.iterdir() if f.is_file()}));print('READY_V93',p['selected_validation_ndcg20'],time.monotonic()-start,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['trajectories','bayes','mlp','export']);arg=ap.parse_args();setup();{'trajectories':trajectories,'bayes':fit_bayes,'mlp':fit_mlp,'export':export}[arg.action]()
