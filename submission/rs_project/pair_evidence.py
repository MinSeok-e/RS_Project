"""Nonoverlapping-query pairwise features for the submitted DeepSets model."""
import json
from pathlib import Path
import numpy as np
import torch
from .data import sha256
def mapping(x,kind):
    return torch.cat([x,x.clamp(-4,4).square()/4],-1) if kind=='personal_quadratic_pairwise' else x

def components(x,y,mask,qw,g,u,reg,gl=0,hessian=True):
    s=torch.einsum('tucf,uf->tuc',x,g[None]+u);w=mask*qw[...,None];p=s.sigmoid();loss=(torch.nn.functional.softplus(-s)*w).sum()+.5*torch.einsum('uf,ufg,ug->',u,reg,u)+gl*g.square().sum();du=torch.einsum('tuc,tucf->uf',(p-1)*w,x);gg=du.sum(0)+2*gl*g;gu=du+torch.einsum('ufg,ug->uf',reg,u)
    if not hessian:return loss,gg,gu
    nf,nu,nc,nd=x.shape;xx=x.reshape(nf*nu,nc,nd);weighted=(x*(w*p*(1-p))[...,None]).reshape(nf*nu,nc,nd);h=torch.bmm(xx.transpose(1,2),weighted).reshape(nf,nu,nd,nd).sum(0);return loss,gg,gu,h

def objective(x,y,mask,qw,g,u,reg,G,hessian=True):
    vals=components(x,y,mask,qw,g,u,reg,gl=0,hessian=hessian);loss,gg,gu=vals[:3];return (loss+.5*g@G@g,gg+G@g,gu,*vals[3:])
def solve(x,y,mask,qw,reg,G,tol=1e-7):
    nu,nd=x.shape[1],x.shape[-1];g=x.new_zeros(nd);u=x.new_zeros(nu,nd);trace=[]
    for it in range(60):
        loss,gg,gu,h=objective(x,y,mask,qw,g,u,reg,G);err=max(float(gg.abs().max()),float(gu.abs().max()));trace.append(dict(iteration=it,objective=float(loss),gradient=err))
        if err<tol:break
        D=h+reg;dh=torch.linalg.solve(D,h);dv=torch.linalg.solve(D,gu[...,None]).squeeze(-1);schur=h.sum(0)+G-torch.bmm(h,dh).sum(0);dg=torch.linalg.solve(schur,gg-torch.einsum('ufg,ug->f',h,dv));du=dv-torch.einsum('ufg,g->uf',dh,dg);descent=(gg*dg).sum()+(gu*du).sum();step=1.
        for _ in range(30):
            ng=g-step*dg;uu=u-step*du;nl=objective(x,y,mask,qw,ng,uu,reg,G,False)[0]
            if float(nl)<=float(loss-.0001*step*descent)+1e-14:break
            step*=.5
        else:raise AssertionError('line search')
        g,u=ng,uu
    assert trace[-1]['gradient']<tol,trace[-1]
    return g,u,trace

def pairs(q,kind):
    xx=q['x'].numpy();yy=q['y'].numpy();mask=q['mask'].numpy();rows=[];maxcount=0
    for i in range(len(xx)):
        idx=np.flatnonzero(mask[i]);order=idx[np.argsort(-xx[i,idx,40],kind='stable')[:60]];a=[];b=[];w=[]
        for gap in [1,3,5,10]:
            for j in range(len(order)-gap):
                ia,ib=order[j],order[j+gap]
                if yy[i,ia]==yy[i,ib]:continue
                weight=abs((1/np.log2(j+2) if j<20 else 0)-(1/np.log2(j+gap+2) if j+gap<20 else 0)) if kind=='discount_pairwise' else 1.
                if weight==0:continue
                if yy[i,ia]<yy[i,ib]:ia,ib=ib,ia
                a.append(ia);b.append(ib);w.append(weight)
        rows.append((np.array(a,dtype=int),np.array(b,dtype=int),np.array(w)));maxcount=max(maxcount,len(a))
    mapped=mapping(q['x'],kind);out=torch.zeros(len(xx),maxcount,mapped.shape[-1]);weights=torch.zeros(len(xx),maxcount)
    for i,(a,b,w) in enumerate(rows):
        if len(a):out[i,:len(a)]=mapped[i,a]-mapped[i,b];weights[i,:len(a)]=torch.tensor(w/w.sum(),dtype=torch.float32)
    np.testing.assert_allclose(weights.sum(1)[weights.sum(1)>0],1,rtol=1e-6,atol=1e-6);return out,weights

def prep(q,features,weights,folds,kind):
    ix=np.concatenate([np.arange(f*610,(f+1)*610) for f in folds]);x=features[ix].cuda().double();w=weights[ix].cuda().double();scale=x[w>0].square().mean(0).sqrt().clamp_min(1e-5);x/=scale;return dict(x=x.reshape(len(folds),610,*x.shape[1:]),w=w.reshape(len(folds),610,-1),scale=scale)
def fit(d,reg):
    x,w=d['x'],d['w'];nd=x.shape[-1];qw=(w.sum(-1)>0).double();qw/=qw.sum();eye=torch.eye(nd,device='cuda',dtype=torch.float64);return solve(x,None,w,qw,2*reg/610*eye[None].repeat(610,1,1),.02*eye)
def logits(x,ck,kind):return torch.einsum('ucf,uf->uc',mapping(x.cuda().double(),kind)/ck['scale'],ck['global_weight'][None]+ck['user_weight'])
def relative(raw,old,pool):
    x=np.zeros((*raw.shape,2),np.float32)
    for q in range(len(raw)):
        reference=raw[q,old[q]&pool[q]];assert len(reference);x[q,:,0]=(raw[q]-reference.mean())/max(reference.std(),1e-3);sorted_ref=np.sort(reference);x[q,:,1]=(np.searchsorted(sorted_ref,raw[q],side='left')+np.searchsorted(sorted_ref,raw[q],side='right'))/(2*len(reference))
    return x[pool]
def pack(x,y,g,n):
    counts=np.bincount(g,minlength=n);assert (counts>0).all() and (np.diff(g)>=0).all();starts=np.r_[0,np.cumsum(counts)[:-1]];col=np.arange(len(g))-starts[g];xx=np.zeros((n,counts.max(),x.shape[1]),np.float32);yy=np.zeros(xx.shape[:2],np.float32);mask=np.zeros_like(yy,bool);xx[g,col]=x;yy[g,col]=y;mask[g,col]=True;np.testing.assert_array_equal(xx[mask],x);return dict(x=torch.from_numpy(xx),y=torch.from_numpy(yy),mask=torch.from_numpy(mask),col=col)

def prepare_features(z,data,full,folder,legacy):
    nf=6 if full else 5;cols=np.r_[np.arange(39),53,54,55];q=pack(z['x'][:,cols],z['y'],z['groups'],nf*610);q['outer']=pack(z['outer_x'][:,cols],np.zeros(len(z['outer_x']),np.float32),z['outer_users'],610);length=np.bincount(data.users[data.train_rows],minlength=610);starts=np.stack([np.maximum(2,np.minimum(length-1,(length*f).astype(int))) for f in [.4,.5,.6,.7,.8]]);counts=np.minimum(length[None]-starts,np.ceil(starts*.25).astype(int));ends=starts+counts
    if full:starts=np.vstack([starts,length]);ends=np.vstack([ends,np.bincount(data.users,minlength=610)])
    allowed={0:[2,3,4],1:[3,4],2:[0,4],3:[0,1],4:[0,1,2]}
    if full:
        for f in range(5):allowed[f]=allowed[f]+[5]
        allowed[5]=list(range(5))
    for f,ff in allowed.items():
        for other in ff:assert np.all((ends[other]<=starts[f])|(ends[f]<=starts[other]))
    old=z['x'][:,53]>.5;oo=z['outer_x'][:,53]>.5;features=[];outerfeatures=[];checks=[]
    for kind in ['personal_pairwise','personal_quadratic_pairwise']:
        target=folder/kind;target.mkdir();xx,ww=pairs(q,kind);oof=np.zeros(q['mask'].shape,np.float32)
        for f in range(nf):
            dd=prep(q,xx,ww,allowed[f],kind);g,u,tr=fit(dd,10.);ck=dict(scale=dd['scale'],global_weight=g,user_weight=u);ix=slice(f*610,(f+1)*610);v=logits(q['x'][ix],ck,kind).float().cpu().numpy();path=target/f'fold{f}.pt';torch.save({k:t.cpu() for k,t in ck.items()},path);replay=torch.load(path,weights_only=True,map_location='cuda');np.testing.assert_array_equal(v,logits(q['x'][ix],replay,kind).float().cpu().numpy());oof[ix]=v;checks.append(dict(kind=kind,fold=f,training_folds=allowed[f],gradient=tr[-1]['gradient']));del dd;torch.cuda.empty_cache()
        dd=prep(q,xx,ww,list(range(nf)),kind);g,u,tr=fit(dd,10.);ck=dict(scale=dd['scale'],global_weight=g,user_weight=u);v=logits(q['outer']['x'],ck,kind).float().cpu().numpy();path=target/'outer.pt';torch.save({k:t.cpu() for k,t in ck.items()},path);replay=torch.load(path,weights_only=True,map_location='cuda');np.testing.assert_array_equal(v,logits(q['outer']['x'],replay,kind).float().cpu().numpy());features.append(relative(oof,q['x'][:,:,39].numpy()>.5,q['mask'].numpy())[old]);outerfeatures.append(relative(v,q['outer']['x'][:,:,39].numpy()>.5,q['outer']['mask'].numpy())[oo]);del dd,xx,ww;torch.cuda.empty_cache();print('PAIR_FEATURE',full,kind,flush=True)
    mask=legacy['mask'].numpy();om=legacy['outer_mask'].numpy();np.testing.assert_array_equal(np.nonzero(mask)[0],z['groups'][old]);np.testing.assert_array_equal(legacy['truth'].numpy()[mask],z['y'][old]);np.testing.assert_array_equal(legacy['outer_users'],z['outer_users'][oo]);np.testing.assert_array_equal(legacy['outer_items'],z['outer_items'][oo]);packed=dict(x=np.column_stack([z['x'][old],*features,legacy['train'].numpy()[mask]]),y=z['y'][old],w=z['w'][old].copy(),groups=z['groups'][old],users=z['users'][old],outer_x=np.column_stack([z['outer_x'][oo],*outerfeatures,legacy['outer'].numpy()[om]]),outer_users=z['outer_users'][oo],outer_items=z['outer_items'][oo]);packed['w']/=packed['w'].mean();assert packed['x'].shape[1]==108;assert np.isfinite(packed['x']).all() and np.isfinite(packed['outer_x']).all()
    if not full:
        original=dict(np.load('report/round415/features.npz'))
        for k,v in packed.items():np.testing.assert_array_equal(v,original[k])
    np.savez_compressed(folder/'features.npz',**packed);(folder/'feature_audit.json').write_text(json.dumps(dict(status='passed',full=full,historical_queries=nf*610,checks=checks,validation_features_exact=not full,held_and_overlapping_targets_excluded=True,sha256=sha256(folder/'features.npz')),indent=2)+'\n');return packed
