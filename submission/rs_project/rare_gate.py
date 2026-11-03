"""Bounded rare-item promotion using agreement with a strong base ranker."""
import numpy as np

def rank_scores(scores, seen, active):
    a=np.asarray(scores).copy();eligible=~seen&active[None,:]
    a[~eligible]=-np.inf;order=np.argsort(-a,axis=1,kind='stable')
    ranks=np.empty(order.shape,dtype=np.int32)
    np.put_along_axis(ranks,order,np.broadcast_to(np.arange(1,a.shape[1]+1),a.shape),1)
    rrf=1/(60+ranks.astype(np.float32));rrf[~eligible|(scores==-1e6)]=0
    return rrf,ranks

def promote(base,expert,seen,counts,max_count,weight,base_cutoff=100):
    b,rank=rank_scores(base,seen,counts>0);r,_=rank_scores(expert,seen,counts>0)
    return promote_transformed(b,r,rank,counts,max_count,weight,base_cutoff)

def promote_transformed(base,expert,base_rank,counts,max_count,weight,base_cutoff=100):
    gate=(counts[None,:]>0)&(counts[None,:]<=max_count)&(base_rank<=base_cutoff)
    return base+weight*gate*np.maximum(expert-base,0)
