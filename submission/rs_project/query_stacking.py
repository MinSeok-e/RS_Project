"""User-disjoint supervised stacking; original transductive CF features are fixed.

All historical queries of a user belong to one cross-fitting fold. This removes
same-user supervised labels from that user's first-stage ranker. It is not a
strict global-time holdout: shared CF features use each historical fold's past.
"""
import numpy as np
import torch


def user_folds(users,n_folds=3,seed=2020):
    unique=np.unique(users);order=np.random.default_rng(seed).permutation(unique)
    assignment={int(u):j%n_folds for j,u in enumerate(order)}
    return np.array([assignment[int(u)] for u in users])


def fold_normalizer(x,mask,indices):
    flat=x[indices][mask[indices]]
    return flat.mean(0),flat.std(0,unbiased=False).clamp_min(1e-5)


def prediction_features(predictions,mask):
    """Per-query scale and rank features; padding cannot affect any statistic."""
    arrays=[];names=[]
    for k in range(predictions.shape[-1]):
        score=predictions[:,:,k];out=np.zeros((*score.shape,4),np.float32)
        for q in range(len(mask)):
            valid=mask[q];s=score[q,valid];rank=np.empty(len(s),int)
            # Candidate order in source caches is ascending item index.
            rank[np.argsort(-s,kind='stable')]=np.arange(len(s))
            exp=np.exp(s-s.max());out[q,valid]=np.column_stack((s,(s-s.mean())/max(float(s.std()),1e-6),1/(rank+60),exp/exp.sum()))
        arrays.append(out);names.extend(f'stack_{k}_{x}' for x in ['score','z','rrf','softmax'])
    joined=np.concatenate(arrays,axis=-1)
    z=joined[:,:,1::4];rrf=joined[:,:,2::4]
    summary=np.stack((z.mean(-1),z.std(-1),rrf.mean(-1),rrf.std(-1)),axis=-1)
    summary[~mask]=0
    return np.concatenate((joined,summary),axis=-1),names+['stack_z_mean','stack_z_sd','stack_rrf_mean','stack_rrf_sd']
