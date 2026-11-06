"""Optional history-length decay, rating inputs, and frequency-scaled anchoring."""
import numpy as np
import torch
from .linear_future import weighted_prefix_matrix


def rating_histories(ctx):
    return [ctx.data.ratings[ctx.data.train_rows[ctx.data.users[ctx.data.train_rows]==u]] for u in range(len(ctx.histories))]


def context_matrix(histories,users,ends,n_items,config,ratings=None):
    fraction=config.get('half_life_fraction',0.)
    if not fraction:x=weighted_prefix_matrix(histories,users,ends,n_items,config['half_life'])
    else:
        x=np.zeros((len(users),n_items),np.float32)
        for j,(u,end) in enumerate(zip(users,ends)):
            half_life=np.clip(fraction*end,config.get('min_half_life',5),config.get('max_half_life',50));h=histories[u][:end]
            x[j,h]=np.exp2(-np.arange(len(h)-1,-1,-1)/half_life)
    power=config.get('input_rating_power',0.)
    if power:
        if ratings is None:raise ValueError('Rating-weighted inputs require aligned fitting ratings')
        for j,(u,end) in enumerate(zip(users,ends)):
            assert len(ratings[u])==len(histories[u]);weights=(np.asarray(ratings[u][:end],np.float32)/5.)**power;weights/=max(float(weights.mean()),1e-8);x[j,histories[u][:end]]*=weights
    return x


def column_anchor_weights(popularity,power=0.):
    weights=popularity.pow(power)
    return weights/weights.mean()
