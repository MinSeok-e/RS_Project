import numpy as np
from .ensemble import transform
from .adaptive_linear_context import context_matrix,rating_histories
from .linear_ae import LinearAE
SPECS=[dict(family='rlae',reg=300.,xi=.5),dict(family='deql',reg=100.,dropout=.5,b=2.)]
def features(ctx,users,items):
 active=np.flatnonzero(ctx.active);mapping=np.full(ctx.x.shape[1],-1);mapping[active]=np.arange(len(active))
 histories=[mapping[h] for h in ctx.histories]
 recent=context_matrix(histories,np.arange(len(histories)),np.array(list(map(len,histories))),len(active),dict(half_life=10,half_life_fraction=.1,input_rating_power=.5),rating_histories(ctx))
 eligible=~ctx.seen&ctx.active[None];values=[];names=[]
 for c in SPECS:
  model=LinearAE(ctx.x[:,active],c)
  for view,q in [('all',ctx.x[:,active]),('adaptive',recent)]:
   score=np.full(ctx.x.shape,-1e6,np.float64);score[:,active]=model.predict(q)
   for label,v in [('raw',score),('z',transform(score,eligible,'zscore')),('rrf',transform(score,eligible,'rrf'))]:
    values.append(v[users,items]);names.append('newlae_'+c['family']+'_'+view+'_'+label)
 return np.stack(values,axis=1).astype(np.float32),names
