"""Historical held-query quality regression for a bounded CE/focus committee.

Ridge strength is selected by grouped-user CV of historical quality differences.
Neither outer validation nor Public scores enter this fit.
"""
import json,os
from pathlib import Path
import numpy as np
import torch
from .data import load_data,sha256

def rrf(scores,mask):
    order=np.argsort(-np.where(mask,scores,-np.inf),axis=1,kind='stable');out=np.zeros_like(scores,dtype=np.float64);np.put_along_axis(out,order,np.broadcast_to(1/(61+np.arange(scores.shape[1])),scores.shape),axis=1);out[~mask]=0;return out

def quality(scores,truth,mask,counts):
    order=np.argsort(-np.where(mask,scores,-np.inf),axis=1,kind='stable')[:,:20];discount=1/np.log2(np.arange(2,22));den=np.array([discount[:min(int(v),20)].sum() for v in counts]);num=(np.take_along_axis(truth,order,1)*discount).sum(1);values=num/np.maximum(den,1e-12)
    # Scalar independent replay includes unretrieved/cold targets in counts.
    for row in range(len(values)):
        ref=sum(1/np.log2(rank+2) for rank,item in enumerate(order[row]) if truth[row,item])/max(sum(1/np.log2(rank+2) for rank in range(min(int(counts[row]),20))),1e-12);assert abs(ref-values[row])<1e-12
    return values

def ridge(x,y,alpha):
    mean=x.mean(0);std=x.std(0).clip(1e-8);z=np.clip((x-mean)/std,-10,10);design=np.column_stack([np.ones(len(z)),z]);penalty=np.eye(design.shape[1])*alpha;penalty[0,0]=0
    gram=design.T@design/len(z)+penalty;rhs=design.T@y/len(z);coef=np.linalg.solve(gram,rhs);grad=design.T@(design@coef-y)/len(z)+penalty@coef;assert np.abs(grad).max()<1e-12
    # Independent tensor arithmetic for the actual regression design.
    td=torch.tensor(design);ty=torch.tensor(y);tp=torch.tensor(penalty);want=torch.linalg.solve(td.T@td/len(z)+tp,td.T@ty/len(z)).numpy();np.testing.assert_allclose(coef,want,atol=1e-12,rtol=1e-10)
    return dict(mean=mean,std=std,coefficient=coef,alpha=np.array(alpha),gradient_max=np.array(np.abs(grad).max()))

def predict(state,x):
    z=np.clip((x-state['mean'])/state['std'],-10,10);return np.column_stack([np.ones(len(z)),z])@state['coefficient']

def fit_gate(x, y, users, n_users):
    fold=np.empty(n_users,int)
    for f,ids in enumerate(np.array_split(np.random.default_rng(257).permutation(n_users),3)):
        fold[ids]=f
    cv=[]
    for alpha in [.001,.01,.1,1.]:
        pred=np.zeros_like(y);assigned=np.zeros(len(y),int)
        for f in range(3):
            train=fold[users]!=f;held=~train
            assert not set(users[train])&set(users[held])
            state=ridge(x[train],y[train],alpha)
            pred[held]=predict(state,x[held]);assigned[held]+=1
        assert (assigned==1).all()
        cv.append(dict(alpha=alpha,mse=float(np.mean((pred-y)**2))))
    selected=min(cv,key=lambda r:r['mse']);state=ridge(x,y,selected['alpha'])
    state['target_std']=np.array(max(float(y.std()),1e-8))
    state['target_mean']=np.array(y.mean())
    return state,cv

def weight(state,context):
    result=.5+.25*np.tanh(predict(state,context)/state['target_std'])
    assert np.isfinite(result).all() and ((result>=.25)&(result<=.75)).all()
    return result

def combine(first,second,focus_weight):
    assert first.shape==second.shape and first.shape[0]==len(focus_weight)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    w=focus_weight.astype(first.dtype)
    return (1-w[:,None])*first+w[:,None]*second

