import gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import hashlib


def digest(rows):return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()

def lag_features(ctx,scores,us,it):
    eligible=~ctx.seen&ctx.active[None];columns=[];names=[]
    active=ctx.active[it];assert not ctx.seen[us,it].any()
    for name,s in scores.items():
        mean=(s*eligible).sum(1)/eligible.sum(1);sd=np.sqrt(((s-mean[:,None])**2*eligible).sum(1)/eligible.sum(1)).clip(1e-8)
        rank=np.argsort(-np.where(eligible,s,-np.inf),axis=1,kind='stable');pos=np.empty_like(rank);np.put_along_axis(pos,rank,np.arange(s.shape[1])[None],axis=1)
        columns.extend([np.where(active,(s[us,it]-mean[us])/sd[us],0),np.where(active,1/(61+pos[us,it]),0)]);names.extend([name+'_z',name+'_rrf'])
    pop=ctx.x.sum(0);rating=np.zeros_like(ctx.x);rows=ctx.data.train_rows;rating[ctx.data.users[rows],ctx.data.items[rows]]=ctx.data.ratings[rows];relative=np.zeros_like(ctx.x)
    for u,h in enumerate(ctx.histories):relative[u,h]=(np.arange(len(h))+1)/len(h)
    columns.extend([np.log1p(pop)[it],(rating.sum(0)/pop.clip(1))[it],(relative.sum(0)/pop.clip(1))[it],active]);names.extend(['logpop','itemrating','itemposition','active'])
    result=np.column_stack(columns).astype(np.float32);assert result.shape[1]==20 and np.isfinite(result).all();return result,names
