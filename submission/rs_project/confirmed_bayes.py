import gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.sparse.csgraph import minimum_spanning_tree


def prepare(raw,bins):
    keep=np.flatnonzero(np.ptp(raw,axis=0)>1e-10);edges=[np.unique(np.quantile(raw[:,j],np.arange(1,bins)/bins)) for j in keep];return dict(keep=keep,edges=edges,cards=np.array([len(v)+1 for v in edges]))

def transform(pp,raw):return np.column_stack([np.searchsorted(edge,raw[:,j],side='right') for j,edge in zip(pp['keep'],pp['edges'])]).astype(np.int16)

def mutual(count):
    p=count/count.sum();a=p.sum(1);b=p.sum(0);mask=p>0;return float(np.sum(p[mask]*np.log((p/np.maximum(a[:,None]*b[None,:],1e-300))[mask])))

def spanning(weights,root):
    n=len(weights);parent=np.full(n,-2,int);parent[root]=-1;visited=[root]
    while len(visited)<n:
        remain=np.flatnonzero(parent==-2);v=weights[np.ix_(visited,remain)];a,b=np.unravel_index(np.argmax(v),v.shape);child=int(remain[b]);parent[child]=visited[a];visited.append(child)
    return parent

def structures(pp,xx,y,w,kind):
    cards=pp['cards'];n=len(cards);mi=np.zeros((2,n,n));classmi=[];mass=np.bincount(y,weights=w,minlength=2);prior=mass/mass.sum()
    for j,cj in enumerate(cards):
        table=np.bincount(y*cj+xx[:,j],weights=w,minlength=2*cj).reshape(2,cj);classmi.append(mutual(table))
        if kind=='naive':continue
        for k in range(j):
            ck=cards[k];count=np.bincount(y*cj*ck+xx[:,j]*ck+xx[:,k],weights=w,minlength=2*cj*ck).reshape(2,cj,ck)
            for label in [0,1]:mi[label,j,k]=mi[label,k,j]=mutual(count[label])
    root=int(np.argmax(classmi));parents=[];audit=[]
    for label in [0,1]:
        matrix=mi[label] if kind=='class_tree' else np.sum(mi*prior[:,None,None],axis=0);par=np.full(n,-1,int) if kind=='naive' else spanning(matrix,root);parents.append(par)
        if kind!='naive':
            got=sum(matrix[j,par[j]] for j in range(n) if par[j]>=0);distance=-(matrix+1e-12);np.fill_diagonal(distance,0);ref=-float(minimum_spanning_tree(distance).sum())-(n-1)*1e-12;np.testing.assert_allclose(got,ref,atol=1e-10,rtol=1e-10);assert np.sum(par<0)==1;audit.append(dict(label=label,root=root,edges=n-1,maximum_tree_weight=float(got)))
    return np.stack(parents),dict(independent_scipy_maximum_spanning_tree=kind!='naive',trees=audit,root_selected_by_training_class_mi=True)

def statistics(raw,y,w,context_raw,context_y,context_w,c):
    pp=prepare(context_raw,c['bins']);support=transform(pp,context_raw);parent,audit=structures(pp,support,context_y.astype(int),context_w,c['kind']);x=transform(pp,raw);y=y.astype(int);mass=np.bincount(y,weights=w,minlength=2);marginal=[];tables=[]
    for label in [0,1]:
        ix=y==label;xx=x[ix];ww=w[ix];mar=[];tab=[]
        for j,card in enumerate(pp['cards']):
            row=np.bincount(xx[:,j],weights=ww,minlength=card);mar.append(row);k=parent[label,j]
            if k<0:tab.append(None)
            else:tab.append(np.bincount(xx[:,k]*card+xx[:,j],weights=ww,minlength=pp['cards'][k]*card).reshape(pp['cards'][k],card))
        marginal.append(mar);tables.append(tab)
    return dict(preprocessor=pp,parents=parent,marginal=marginal,tables=tables,mass=mass,config=c,structure_check=audit)

def model(stats,alpha):
    logs=[]
    for label in [0,1]:
        nodes=[]
        for j,counts in enumerate(stats['marginal'][label]):
            marginal=(counts+.5)/(counts.sum()+.5*len(counts));table=stats['tables'][label][j]
            if table is None:prob=marginal
            else:prob=(table+alpha*marginal[None])/(table.sum(1,keepdims=True)+alpha)
            np.testing.assert_allclose(prob.sum(-1),1,atol=1e-12,rtol=0);assert (prob>0).all();nodes.append(np.log(prob))
        logs.append(nodes)
    return dict(preprocessor=stats['preprocessor'],parents=stats['parents'],logtables=logs,logprior=np.log(stats['mass']/stats['mass'].sum()),alpha=alpha,config=stats['config'],structure_check=stats['structure_check'])

def logpdf(m,x):
    scores=np.zeros((len(x),2))
    for label in [0,1]:
        for j,table in enumerate(m['logtables'][label]):
            k=m['parents'][label,j];scores[:,label]+=table[x[:,j]] if k<0 else table[x[:,k],x[:,j]]
    return scores

def predict(m,raw):
    v=logpdf(m,transform(m['preprocessor'],raw))+m['logprior'][None];score=v[:,1]-v[:,0];assert np.isfinite(score).all();return score
