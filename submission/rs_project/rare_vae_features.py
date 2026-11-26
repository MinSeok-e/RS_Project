"""Replay historical VAE features and fit five full-data serving teachers."""
import argparse, gc, json, os
from pathlib import Path
import numpy as np
import torch
from .data import load_data, sha256
from .rerank import context, inner_context
from .submission_bases import full_context
from .ensemble import transform
from .io_utils import dump
from .rare_vae_teacher import train, restore, mathcheck, digest


def raw_features(ss,ctx,users,items):
    mean=np.mean(ss,0);eligible=(ctx.x==0)&ctx.active[None]
    assert eligible[users,items].all()
    rrf=transform(mean,eligible,'rrf');individual=[transform(s,eligible,'rrf') for s in ss]
    deviation=np.std(individual,axis=0);count=eligible.sum(1,keepdims=True)
    center=(mean-(mean*eligible).sum(1,keepdims=True)/count)*eligible
    std=np.sqrt((center*center).sum(1,keepdims=True)/count).clip(.001)
    raw=np.stack([rrf[users,items],(center/std)[users,items],deviation[users,items]],1).astype(np.float32)
    manual=[]
    for s in [mean,*ss]:
        ranks=np.zeros_like(s)
        for u in range(len(s)):
            ids=np.flatnonzero(eligible[u]);order=ids[np.argsort(-s[u,ids],kind='stable')]
            ranks[u,order]=1/(61+np.arange(len(ids)))
        manual.append(ranks)
    np.testing.assert_allclose(raw[:,0],manual[0][users,items],rtol=1e-6,atol=1e-9)
    np.testing.assert_allclose(raw[:,2],np.std(manual[1:],axis=0)[users,items],rtol=1e-6,atol=1e-9)
    for u in [0,1,69,300,609]:
        vals=mean[u,eligible[u]].astype(float);select=users==u
        want=(mean[u,items[select]].astype(float)-vals.mean())/max(vals.std(),.001)
        np.testing.assert_allclose(raw[select,1],want,atol=3e-6,rtol=3e-6)
    return dict(raw=raw,pop=ctx.x.sum(0)[items],users=users,items=items)


def augment(q,c,out,full):
    root=Path(out)/'features';cache=Path(c['historical_features'])
    meta=json.loads((cache/'features.json').read_text());raws=[];pops=[];paths=[]
    for e in meta['checks'] if full else meta['checks'][:-1]:
        path=root/(e['fold']+'.npz');paths.append(path)
        with np.load(path) as z,np.load(cache/(e['fold']+'.npz')) as old:
            for key in ['users','items']:np.testing.assert_array_equal(z[key],old[key])
            raws.append(z['raw']);pops.append(z['pop'])
    raw=np.concatenate(raws);pop=np.concatenate(pops);mean=raw.mean(0);std=raw.std(0).clip(1e-8)
    path=root/('serving.npz' if full else 'outer.npz');paths.append(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(q['outer_users'],z['users']);np.testing.assert_array_equal(q['outer_items'],z['items'])
        outer=z['raw'];outerpop=z['pop']
    assert len(raw)==int(q['mask'].sum()) and len(outer)==int(q['outer_mask'].sum())
    a=np.clip((raw-mean)/std,-10,10)*((pop>=1)&(pop<=5))[:,None]
    b=np.clip((outer-mean)/std,-10,10)*((outerpop>=1)&(outerpop<=5))[:,None]
    for key,v,mask in [('train',a,q['mask']),('outer',b,q['outer_mask'])]:
        packed=torch.zeros((*mask.shape,3),device='cuda');packed[mask]=torch.tensor(v,device='cuda')
        q[key]=torch.cat([q[key],packed],-1)
    if not full:
        prior=json.loads((Path(c['focus_reference'])/'feature_proof.json').read_text())
        np.testing.assert_array_equal(mean,prior['mean']);np.testing.assert_array_equal(std,prior['std'])
    return dict(mean=mean.tolist(),std=std.tolist(),gating='fit_support_1_to_5',historical_queries=len(q['users'])),paths


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['extract','seed','serving']);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int)
    a=ap.parse_args();assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    c=json.loads(a.config.read_text());d=load_data('../data');out=a.out;out.mkdir(parents=True,exist_ok=True);folder=out/'features';folder.mkdir(exist_ok=True)
    p=c['teacher_protocol'];kind='large_multiscale_vae'
    if a.mode=='extract':
        assert '3090' in torch.cuda.get_device_name();checks=mathcheck(p);ctx=context(d,d.train_rows,d.valid_rows)
        s,ck,_=train(ctx.histories,d.shape[1],p,kind,2020,2)
        old=torch.load('report/round351/smoke/large_multiscale_vae/fold2/model.pt',weights_only=True)
        for k,v in ck['state'].items():torch.testing.assert_close(v,old['state'][k],atol=0,rtol=0)
        assert ck['losses']==old['losses'];np.testing.assert_array_equal(s,restore(old,ctx.histories,d.shape[1]))
        del s,ck,old;gc.collect();torch.cuda.empty_cache();sources={};rankers=[]
        cache=Path(c['historical_features']);meta=json.loads((cache/'features.json').read_text())
        for e in meta['checks']:
            ctx=context(d,d.train_rows,[]) if e['fold']=='outer' else inner_context(d,e['fraction'])
            assert digest(ctx.data.train_rows.astype('<i8'))==e['past_rows_sha256']
            assert not np.intersect1d(ctx.data.train_rows,d.valid_rows).size
            origin=Path(c['feature_reference'])/e['fold'];check=json.loads((origin/'preparation.json').read_text());assert check['status']=='passed'
            assert sha256(origin/'features.npz')==check['feature_sha256'] and digest(ctx.x)==check['fit_matrix_sha256'];ss=[]
            for r in check['checkpoints']:
                path=Path(r['path']);assert sha256(path)==r['sha256'];ck=torch.load(path,weights_only=True)
                assert ck['epochs']==c['teacher_epochs'] and all(ck['protocol'][k]==v for k,v in p.items())
                ss.append(restore(ck,ctx.histories,d.shape[1]));sources[str(path.resolve())]=sha256(path)
                rankers.append(dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path)))
            with np.load(cache/(e['fold']+'.npz')) as z:users=z['users'];items=z['items']
            got=raw_features(ss,ctx,users,items)
            with np.load(origin/'features.npz') as z:
                for k,v in got.items():np.testing.assert_array_equal(v,z[k])
            path=folder/(e['fold']+'.npz');np.savez_compressed(path,**got);sources[str(path.resolve())]=sha256(path)
            for path in [origin/'preparation.json',origin/'features.npz',cache/(e['fold']+'.npz')]:sources[str(path.resolve())]=sha256(path)
            print('EXACT_FEATURES',e['fold'],flush=True);del ss,got,ck;gc.collect();torch.cuda.empty_cache()
        dump(out/'teacher_extraction.json',dict(status='passed',checks=checks,smoke_training_weights_exact=True,all_six_prefix_features_exact=True,artifacts=sources,rankers=rankers,data_hashes=d.hashes))
    elif a.mode=='seed':
        assert '3090' in torch.cuda.get_device_name();assert json.loads((out/'teacher_extraction.json').read_text())['status']=='passed'
        assert a.seed in c['teacher_seeds'];ctx=full_context(d);stage=out/'teachers'/f'seed{a.seed}';stage.mkdir(parents=True,exist_ok=False)
        s,ck,_=train(ctx.histories,d.shape[1],p,kind,a.seed,c['teacher_epochs']);path=stage/'model.pt';torch.save(ck,path)
        np.testing.assert_array_equal(s,restore(torch.load(path,weights_only=True),ctx.histories,d.shape[1]));np.save(stage/'scores.npy',s)
        dump(stage/'audit.json',dict(status='passed',seed=a.seed,fit_interactions=len(ctx.data.train_rows),fit_matrix_sha256=digest(ctx.x),checkpoint_exact=True,checkpoint_sha256=sha256(path),scores_sha256=sha256(stage/'scores.npy'),data_hashes=d.hashes,seconds=ck['seconds'],peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        print('FULL_TEACHER_COMPLETE',a.seed,ck['seconds'],flush=True)
    else:
        ctx=full_context(d);q=torch.load(Path(c['prepared_parent'])/'full/head_inputs.pt',map_location='cpu',weights_only=False);ss=[];rankers=[];sources={}
        for seed in c['teacher_seeds']:
            stage=out/'teachers'/f'seed{seed}';audit=json.loads((stage/'audit.json').read_text());assert audit['status']=='passed' and audit['fit_interactions']==80621 and audit['data_hashes']==d.hashes and audit['fit_matrix_sha256']==digest(ctx.x)
            assert sha256(stage/'model.pt')==audit['checkpoint_sha256'];assert sha256(stage/'scores.npy')==audit['scores_sha256'];ss.append(np.load(stage/'scores.npy'))
            rankers.append(dict(checkpoint=str((stage/'model.pt').resolve()),checkpoint_sha256=audit['checkpoint_sha256']))
            for path in [stage/'model.pt',stage/'scores.npy',stage/'audit.json']:sources[str(path.resolve())]=sha256(path)
        got=raw_features(ss,ctx,q['outer_users'],q['outer_items']);np.savez_compressed(folder/'serving.npz',**got)
        sources[str((folder/'serving.npz').resolve())]=sha256(folder/'serving.npz')
        dump(out/'teacher_full_audit.json',dict(status='passed',rankers=rankers,artifacts=sources,fit_interactions=80621,independent_features=True,data_hashes=d.hashes))
        print('SERVING_FEATURES_COMPLETE',flush=True)

if __name__=='__main__':main()
