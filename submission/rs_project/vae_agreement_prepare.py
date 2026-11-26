"""Fixed VAE agreement retrieval and real candidate features for one model."""
import gc,json
from pathlib import Path
import numpy as np
import torch
from .rare_candidate import features,top_mask,rr
from .ensemble import transform
from .context_models import descriptors
from .future_rare_refit import stage_entries
from .absolute_tail import pack
from .rare_vae_teacher import digest
from .data import sha256
from .io_utils import dump


def vae_scores(c,ctx,name):
    inputs=[]
    if name!='serving':
        root=Path(c['historical_score_root'])/name;au=json.loads((root/'audit.json').read_text())
        assert au['status']=='passed' and au['fit_matrix_sha256']==digest(ctx.x) and au['score_sha256']==sha256(root/'scores.npz')
        with np.load(root/'scores.npz') as z:s=z['scores'];dev=z['deviation']
        inputs.extend([root/'audit.json',root/'scores.npz'])
    else:
        vals=[];root=Path(c['vae_parent'])
        for seed in range(2020,2025):
            folder=root/'teachers'/f'seed{seed}';check=json.loads((folder/'audit.json').read_text())
            assert check['status']=='passed' and check['fit_interactions']==80621 and check['fit_matrix_sha256']==digest(ctx.x) and check['scores_sha256']==sha256(folder/'scores.npy')
            vals.append(np.load(folder/'scores.npy'));inputs.extend([folder/'scores.npy',folder/'audit.json'])
        s=np.mean(vals,0);eligible=~ctx.seen&ctx.active[None];dev=np.std([transform(v,eligible,'rrf') for v in vals],0)
    return s,dev,inputs


def prepare(data,c,full,stage):
    parent=Path(c['parent_reference_full'])/('full' if full else 'validation');rows=[];inputs=[];checks=[]
    for name,serving,ctx,original in stage_entries(data,c,full):
        path=parent/(name+'_rows.npz');inputs.append(path)
        with np.load(path) as z:prior={k:z[k] for k in z.files}
        path=parent/(name+'_scores.npz');inputs.append(path)
        with np.load(path) as z:scores={k:z[k] for k in z.files}
        vae,dev,paths=vae_scores(c,ctx,name);inputs.extend(paths);old=np.zeros(data.shape,bool);old[original['users'],original['items']]=True
        abs_pool=np.zeros_like(old);abs_pool[prior['users'],prior['items']]=True;np.testing.assert_array_equal(prior['old'],old[prior['users'],prior['items']])
        pop=ctx.x.sum(0);eligible=~ctx.seen&ctx.active[None];rare=eligible&(pop[None]>=1)&(pop[None]<=5);mid=eligible&(pop[None]>=1)&(pop[None]<=20)
        selected=old|top_mask(transform(vae,eligible,'rrf')-dev,rare&~old,c['added_candidates'])
        # These fixed label-free background rows set normalization and padding.
        background=abs_pool|selected|top_mask(vae,rare&~old,c['added_candidates'])|top_mask(vae,mid&~old,c['added_candidates']);us,it=np.nonzero(background)
        assert not ctx.seen[us,it].any() and ctx.active[it].all()
        path=parent/'serving_signals.npz' if name=='serving' else Path('report/round48')/(name+'_signals.npz');inputs.append(path)
        with np.load(path) as z:sig={k:z[k] for k in z.files}
        feat,names=features(ctx,sig,us,it);extra=[]
        for kind in ['signed','absolute']:
            for label,a in [('raw',scores[kind]),('z',transform(scores[kind],eligible,'zscore')),('rrf',rr(scores[kind],eligible)),('tailrrf',rr(scores[kind],rare))]:extra.append(a[us,it]);names.append(kind+'_'+label)
        feat=np.column_stack([feat,*extra]).astype(np.float32);ix=np.searchsorted(us*data.shape[1]+it,prior['users']*data.shape[1]+prior['items']);np.testing.assert_array_equal(feat[ix],prior['features'])
        vv=[vae,transform(vae,eligible,'zscore'),rr(vae,eligible),rr(vae,rare),dev];feat=np.column_stack([feat,*[v[us,it] for v in vv]]).astype(np.float32);names+=['vae_raw','vae_z','vae_rrf','vae_tailrrf','vae_seed_std'];assert feat.shape[1]==39 and np.isfinite(feat).all();teachers=[]
        for j in range(4):
            dense=np.zeros(data.shape,np.float32);dense[prior['users'],prior['items']]=prior['teachers'][j];teachers.append(dense[us,it])
        truth=np.zeros(data.shape,bool);future=[]
        if not serving:
            for u,h in enumerate(ctx.histories):
                ids=ctx.data.valid_rows[ctx.data.users[ctx.data.valid_rows]==u]
                if name!='outer':ids=ids[:int(np.ceil(len(h)*.25))]
                future.extend(ids);truth[u,data.items[ids]]=True
            if not full:assert not np.intersect1d(future,data.valid_rows).size
            np.testing.assert_array_equal(truth[prior['users'],prior['items']],prior['truth'].astype(bool))
        assert not (truth&ctx.seen).any();row=dict(features=feat,old=old[us,it],truth=truth[us,it].astype(np.float32),teachers=np.stack(teachers),pop=pop[it],users=us,items=it,groups=background.sum(1),pool=selected[us,it],context=descriptors(ctx))
        if not full:
            path=Path(c['historical_row_root'])/(name+'_rows.npz');inputs.append(path)
            with np.load(path) as z:
                for key,value in row.items():np.testing.assert_array_equal(value,z['pools'][4] if key=='pool' else z[key],err_msg=name+'/'+key)
        np.savez_compressed(stage/(name+'_rows.npz'),**row)
        if serving:outerrow=row
        else:rows.append(row)
        checks.append(dict(fold=name,past_rows=len(ctx.data.train_rows),fit_hash=digest(ctx.x),targets=len(future),background=int(background.sum()),candidates=int(selected.sum()),original34features_exact=True,validation_all_features_and_teachers_exact=not full));print('PREPARED',full,name,flush=True)
        del scores,sig;gc.collect();torch.cuda.empty_cache()
    raw=np.concatenate([r['features'] for r in rows]);mean=raw.mean(0);std=raw.std(0).clip(.001);cx=np.concatenate([r['context'] for r in rows]);cm=cx.mean(0);cs=cx.std(0).clip(.001)
    def packed(rrr):
        b=pack(rrr,mean,std,cm,cs);b['pool']=torch.zeros_like(b['mask']);b['pool'][b['mask']]=torch.tensor(np.concatenate([r['pool'] for r in rrr]));return b
    a=packed(rows);b=packed([outerrow]);xx=a['x'][a['old']].double().cuda();phi=torch.cat([torch.ones(len(xx),1,device='cuda',dtype=torch.float64),xx,xx.square().clamp_max(16)/4],1);gram=phi.T@phi+torch.eye(phi.shape[1],device='cuda',dtype=phi.dtype);initial=[]
    for j in range(4):y=a['teachers'][j][a['old']].double().cuda();initial.append(torch.linalg.solve(gram,phi.T@y).float().cpu())
    q=dict(train=a,outer=b,init=torch.stack(initial),mean=mean,std=std,context_mean=cm,context_std=cs,shape=data.shape,feature_names=names)
    if not full:
        path=Path(c['historical_row_root'])/'prepared.pt';inputs.append(path);prior=torch.load(path,map_location='cpu',weights_only=False)
        for k in ['init','mean','std','context_mean','context_std']:np.testing.assert_array_equal(q[k],prior[k])
        for name in ['train','outer']:
            for k,v in q[name].items():torch.testing.assert_close(v,prior[name]['pools'][4] if k=='pool' else prior[name][k],atol=0,rtol=0)
    torch.save(q,stage/'prepared.pt');dump(stage/'preparation_audit.json',dict(status='passed',checks=checks,historical_queries=len(a['users']),validation_exact=not full,prepared_sha256=sha256(stage/'prepared.pt')))
    return q,inputs
