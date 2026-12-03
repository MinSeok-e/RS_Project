import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def transform(z,key,groups,pred,mu,sd,rawold):
    old=z[key][:,53]>.5;added=np.flatnonzero(~old);scores=np.empty((len(old),4),np.float32);scores[old]=rawold;scores[~old]=pred
    features=np.empty((len(added),20),np.float32);where=np.full(len(old),-1,int);where[added]=np.arange(len(added))
    for q in np.unique(groups):
        ii=np.flatnonzero(groups==q);orig=ii[old[ii]];new=ii[~old[ii]];vv=scores[new];ref=scores[orig];f=np.empty((len(new),20),np.float32)
        for j in range(4):
            s=ref[:,j];v=vv[:,j];r=np.searchsorted(np.sort(-s),-v,side='left');mean=s.mean();scale=max(float(s.std()),1e-6);denom=np.exp(s-s.max()).sum();mass=np.exp(np.clip(v-s.max(),-80,80))/denom
            f[:,4*j:4*j+4]=np.column_stack([v,(v-mean)/scale,1/(r+60),mass])
        zs=f[:,1:16:4];rr=f[:,2:16:4];f[:,16:]=np.stack([zs.mean(1),zs.std(1),rr.mean(1),rr.std(1)],1);features[where[new]]=f
    assert np.isfinite(features).all();z[key][np.ix_(added,np.arange(61,81))]=(features-mu[1:21])/sd[1:21]
    return dict(added_rows=len(added),max_abs_standardized=float(np.max(np.abs(z[key][added,61:81]))))
