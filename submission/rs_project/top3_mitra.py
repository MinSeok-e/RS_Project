"""Pinned AutoGluon Mitra loader with the author-provided support cache.
Foundation and support-cache revisions are fixed in top3_foundations.json.
"""
import json,os,gc,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ast,importlib,types
sys.path.insert(0,'report/round683/deps')
import einops
from .data import sha256


def official():
    root=Path('report/round682/deps')
    audit=json.loads(Path('report/round682/audit.json').read_text())
    for f,h in audit['source_hashes'].items():assert sha256(root/f)==h
    package=types.ModuleType('rs_mitra');package.__path__=[str((root/'autogluon/tabular/models/mitra').resolve())];sys.modules['rs_mitra']=package
    code=importlib.import_module('rs_mitra._internal.models.tab2d')
    patches=Path('report/round681/source/src/mitra_finetune/patches.py')
    proof=json.loads(Path('report/round681/source_audit.json').read_text())
    expected=next(v['sha256'] for v in proof['files'] if v['file']=='src/mitra_finetune/patches.py')
    assert sha256(patches)==expected
    func=next(n for n in ast.parse(patches.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='install_support_cache_patch')
    names={'_support_pass','_query_half_layer','_cached_forward'}
    nodes=[n for n in func.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==3
    env=dict(torch=torch,einops=einops,_Task=code.Task,budget_gb=12.,_orig_forward=code.Tab2D.forward)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(patches),'exec'),env)
    return code,env['_cached_forward'],dict(package_audit_sha256=sha256('report/round682/audit.json'),author_cache_patch_sha256=expected,author_revision=proof['revision'])

def choose(z,rows,seed):
    rng=np.random.default_rng(seed);counts=np.bincount(z['groups']);starts=np.r_[0,np.cumsum(counts)]
    valid=[q for q in range(len(counts)) if np.any(z['y'][starts[q]:starts[q+1]]>0) and np.count_nonzero(z['y'][starts[q]:starts[q+1]]==0)>=7]
    queries=rng.choice(valid,rows//8,False);out=[]
    for q in queries:
        ix=np.arange(starts[q],starts[q+1]);yy=z['y'][ix]
        out.append(int(rng.choice(ix[yy>0])));out.extend(rng.choice(ix[yy==0],7,False).tolist())
    return rng.permutation(np.asarray(out,np.int64))

def inputs(x,y,test):
    xs=torch.as_tensor(x,device='cuda')[None];ys=torch.as_tensor(y,device='cuda')[None]
    xq=torch.as_tensor(test,device='cuda')[None]
    return xs,ys,xq,torch.zeros((1,x.shape[1]),device='cuda',dtype=torch.bool),torch.zeros((1,len(x)),device='cuda',dtype=torch.bool),torch.zeros((1,len(test)),device='cuda',dtype=torch.bool)
