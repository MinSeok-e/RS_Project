"""EASE-anchored linear prediction trained on fit-only random prefixes."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.linalg import solve


def ease_weights(x,regularization=300):
    x=np.asarray(x,np.float64);a=x@x.T;a.flat[::len(a)+1]+=regularization
    ax=solve(a,x,assume_a='pos');diag=1-np.sum(x*ax,axis=0)
    b=(x.T@ax)/diag;np.fill_diagonal(b,0)
    return b.astype(np.float32)


def independent_positive_loss(scores,positive,allowed):
    """Each positive competes with negatives, without other positive targets."""
    negative=allowed&~positive
    valid=positive.any(1)&negative.any(1)
    if not valid.any():return scores.sum()*0
    log_neg=torch.logsumexp(scores.masked_fill(~negative,-1e4),dim=1)
    loss=(F.softplus(log_neg[:,None]-scores)*positive).sum(1)/positive.sum(1).clamp_min(1)
    return loss[valid].mean()


def weighted_prefix_matrix(histories,users,ends,n_items,half_life=20):
    x=np.zeros((len(users),n_items),np.float32)
    for j,(u,end) in enumerate(zip(users,ends)):
        h=histories[u][:end];w=np.exp2(-np.arange(len(h)-1,-1,-1)/half_life) if half_life else 1.
        x[j,h]=w
    return x
