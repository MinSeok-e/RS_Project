"""Nested historical-query exclusion and full-data quality-gate refit.

Exclusion is at query-fold level. The inherited CF feature pipeline is not a
fully temporal or user-disjoint cross-fit; grouped-user CV applies to the gate.
"""
import argparse
import gc
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .data import sha256
from .io_utils import dump
from .mapped_linear import MappedLinear
from .served_population_refit import parent_state
from .positive_focus import KINDS, MODES, Residual, confidence, fit as fit_focus
from .warmup_lookahead import fit as fit_ce
from .context_quality_gate import rrf, quality, fit_gate, weight


def load_queries(c, full):
    path = Path(c['prepared_parent'])/'full/head_inputs.pt' if full else Path('report/round44/prepared.pt')
    old = torch.load(path, map_location='cpu', weights_only=False)
    keys = ['train','truth','mask','users','context','rating','fold_index','outer_context','idcg','shape']
    q = {k:old[k] for k in keys}
    if full:
        # IDCG stores the count capped at20; invert its exact float32 lookup,
        # then recompute float64 IDCG. This preserves cold/unretrieved targets.
        ideal = np.cumsum(1/np.log2(np.arange(2,22))).astype(np.float32)
        ids = np.argmin(np.abs(q['idcg'].numpy()[:,None]-ideal[None]), axis=1)
        np.testing.assert_array_equal(q['idcg'].numpy(),ideal[ids])
        q['true_counts'] = ids+1
    else:
        q['true_counts'] = old['true_counts'].numpy()
    assert len(q['users']) == (3660 if full else 3050)
    assert int(q['fold_index'].max()) == (5 if full else 4)
    del old
    for key in keys:
        if isinstance(q[key],torch.Tensor):q[key]=q[key].cuda()
    torch.testing.assert_close(q['rating']>0,q['truth'].bool())
    return q,path


def excluded(q, folds):
    result=dict(q);held=torch.zeros(len(q['truth']),device='cuda',dtype=torch.bool)
    for f in folds:held|=q['fold_index']==f
    result['truth']=q['truth'].clone();result['truth'][held]=0
    assert not result['truth'][held].any()
    return result,held


@torch.no_grad()
def predictions(m,q):
    return m(q['train'],q['mask'],q['users'],q['context'])


def pair_fit(q,folds,seed):
    qq,held=excluded(q,folds);torch.manual_seed(seed)
    m=MappedLinear(q['shape'][0],'quadratic').cuda()
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    y=qq['truth'];valid=y.sum(1)>0;raw=valid.float()
    counts=torch.zeros(q['shape'][0],device='cuda').scatter_add_(0,q['users'],raw)
    rng=np.random.default_rng(seed)
    boot=np.bincount(rng.integers(q['shape'][0],size=q['shape'][0]),minlength=q['shape'][0])
    boot=torch.tensor(boot/boot.mean(),device='cuda',dtype=torch.float32)
    w=boot[q['users']]*raw/counts[q['users']].clamp_min(1e-8)
    assert not w[held].any()
    for _ in range(100):
        pred=predictions_train(m,q)
        per=-(pred.log_softmax(1)*y).sum(1)/y.sum(1).clamp_min(1)
        loss=(per*w).sum()/w.sum().clamp_min(1)+m.penalty(dict(user_penalty=10,context_penalty=1))
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),100);opt.step()
    return m,float(loss.detach())


def predictions_train(m,q):
    return m(q['train'],q['mask'],q['users'],q['context'])


def make_pair(a,c,q,out):
    n=6 if a.full else 5;pairs=list(itertools.combinations(range(n),2))
    folds=(0,) if a.index==-1 else pairs[a.index];checks=[]
    for seed in c['seeds']:
        m,loss=pair_fit(q,folds,seed);state={k:v.cpu() for k,v in m.state_dict().items()}
        if not a.full:
            old=torch.load(Path('report/round225/pairs')/str(a.index)/f'seed{seed}.pt',map_location='cpu',weights_only=True)['state']
            for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
        elif a.index==-1:
            old=torch.load(Path(c['prepared_parent'])/'full/oof_teachers'/f'fold0_seed{seed}.pt',map_location='cpu',weights_only=True)['state']
            for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
        p=out/f'seed{seed}.pt';torch.save(dict(state=state,seed=seed,omitted_folds=list(folds),epochs=100),p)
        scores=predictions(m,q).cpu().numpy();m.load_state_dict(torch.load(p,map_location='cuda',weights_only=True)['state'])
        np.testing.assert_array_equal(scores,predictions(m,q).cpu().numpy())
        sp=out/f'scores_seed{seed}.npy';np.save(sp,scores)
        checks.append(dict(seed=seed,loss=loss,model_sha256=sha256(p),score_sha256=sha256(sp)))
        print('PAIR',folds,seed,loss,flush=True);del m;gc.collect();torch.cuda.empty_cache()
    return dict(omitted_folds=list(folds),checks=checks,epochs=100)


@torch.no_grad()
def nested(c,q,root,full,fold,seed):
    n=6 if full else 5;pairs=list(itertools.combinations(range(n),2))
    output=torch.zeros_like(q['truth']);assigned=torch.zeros(len(output),device='cuda');proof=[]
    for g in range(n):
        if g==fold:
            path=(Path(c['prepared_parent'])/'full/oof_teachers' if full else Path('report/round54/teachers'))/f'fold{fold}_seed{seed}.pt'
            ck=torch.load(path,map_location='cuda',weights_only=True)
            assert ck['fold' if full else 'omitted_fold']==fold and ck['seed']==seed
            m=MappedLinear(q['shape'][0],'quadratic').cuda();m.load_state_dict(ck['state'])
            values=predictions(m,q)
        else:
            ix=pairs.index(tuple(sorted([fold,g])))
            folder=root/'full/pairs'/str(ix) if full else Path('report/round225/pairs')/str(ix)
            meta=json.loads((folder/'results.json').read_text());assert meta['status']=='passed'
            path=folder/f'seed{seed}.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
            assert sorted(ck['omitted_folds'])==sorted([fold,g]) and ck['epochs']==100
            sp=folder/f'scores_seed{seed}.npy';entry=next(v for v in meta['checks'] if v['seed']==seed)
            assert sha256(path)==entry['model_sha256'] and sha256(sp)==entry['score_sha256']
            values=torch.tensor(np.load(sp),device='cuda')
        held=q['fold_index']==g;output[held]=values[held];assigned[held]+=1
        proof.append(dict(query_fold=g,omitted=fold,source=str(path.resolve()),sha256=sha256(path)))
    assert (assigned==1).all()
    return output,proof


def make_oof(a,c,q,out):
    fold=a.index//2;kind=['ce','focus'][a.index%2];teachers=[];proof=[]
    for seed in c['seeds']:
        t,p=nested(c,q,a.out,a.full,fold,seed);teachers.append(t);proof.append(p)
    qq,held=excluded(q,[fold]);assert held.sum()==610
    precision=confidence(torch.stack(teachers),q['mask']);branches={};checks=[]
    for branch in KINDS:
        folder=out/branch;folder.mkdir();bags=[]
        for seed,t in zip(c['seeds'],teachers):
            parent,pp=parent_state(c,a.full,seed)
            m,loss=(fit_ce if kind=='ce' else fit_focus)(qq,t,parent,branch,seed,precision,60)
            state={k:v.cpu() for k,v in m.state_dict().items()}
            if not a.full:
                prior=Path('report/round257/full')/kind/f'fold{fold}'/branch
                old=torch.load(prior/f'seed{seed}.pt',map_location='cpu',weights_only=True)['state']
                for k,v in state.items():torch.testing.assert_close(v,old[k],atol=0,rtol=0)
                tr=torch.load(prior/f'seed{seed}_trajectory.pt',map_location='cpu',weights_only=True)
                for key in ['trajectory','before_sync','gradients']:
                    torch.testing.assert_close(tr[key],m.lookahead_trace[key],atol=0,rtol=0)
            p=folder/f'seed{seed}.pt';torch.save(dict(state=state,seed=seed,branch=branch,kind=kind,held_fold=fold),p)
            with torch.no_grad():s=m(q['train'][held],q['mask'][held],q['users'][held],q['context'][held],teacher=t[held]).cpu().numpy()
            restored=Residual(q['shape'][0],MODES[branch],parent).cuda();restored.load_state_dict(torch.load(p,map_location='cuda',weights_only=True)['state'])
            with torch.no_grad():np.testing.assert_array_equal(s,restored(q['train'][held],q['mask'][held],q['users'][held],q['context'][held],teacher=t[held]).cpu().numpy())
            bags.append(s);checks.append(dict(path=str(p.resolve()),sha256=sha256(p),parent=str(pp.resolve()),parent_sha256=sha256(pp),seed=seed,branch=branch,loss=loss,checkpoint_exact=True))
            print('OOF',a.full,fold,kind,branch,seed,loss,flush=True)
            del m,restored,parent;gc.collect();torch.cuda.empty_cache()
        branches[branch]=np.mean(bags,0)
    indices=torch.where(held)[0].cpu().numpy()
    if not a.full:
        with np.load(Path('report/round257/full')/kind/f'fold{fold}/held_predictions.npz') as old:
            np.testing.assert_array_equal(indices,old['indices'])
            for branch,s in branches.items():np.testing.assert_array_equal(s,old[branch])
    p=out/'held_predictions.npz';np.savez_compressed(p,indices=indices,**branches)
    return dict(kind=kind,held_fold=fold,held_fit_weights_zero=True,checks=checks,teacher_proofs=proof,prediction_sha256=sha256(p),validation_exact=not a.full)


def make_gate(a,c,q,out):
    n=6 if a.full else 5;mask=q['mask'].cpu().numpy();truth=q['truth'].cpu().numpy()
    x=q['context'].cpu().numpy().astype(float);ox=q['outer_context'].cpu().numpy().astype(float)
    users=q['users'].cpu().numpy();targets={};sources=[]
    for kind in ['ce','focus']:
        scores=np.zeros(mask.shape,dtype=np.float64);assigned=np.zeros(len(mask),int)
        for f in range(n):
            folder=a.out/('full' if a.full else 'validation')/'oof'/f'{f}_{kind}'
            meta=json.loads((folder/'results.json').read_text());assert meta['status']=='passed' and meta['held_fit_weights_zero']
            path=folder/'held_predictions.npz';assert sha256(path)==meta['prediction_sha256']
            for r in meta['checks']:assert sha256(r['path'])==r['sha256']
            with np.load(path) as z:
                ix=z['indices'];np.testing.assert_array_equal(q['fold_index'][ix].cpu(),f)
                scores[ix]=np.mean([rrf(z[b],mask[ix]) for b in KINDS],0);assigned[ix]+=1
            sources.append(dict(path=str(path.resolve()),sha256=sha256(path)))
        assert (assigned==1).all();targets[kind]=quality(scores,truth,mask,q['true_counts'])
    y=targets['focus']-targets['ce'];state,cv=fit_gate(x,y,users,q['shape'][0])
    path=out/'gate.npz';np.savez_compressed(path,**state);replay=dict(np.load(path))
    w=weight(state,ox);np.testing.assert_array_equal(w,weight(replay,ox))
    np.save(out/'weights.npy',w)
    np.savez_compressed(out/'targets.npz',ce=targets['ce'],focus=targets['focus'],delta=y,context=x,users=users)
    if not a.full:
        with np.load('report/round257/gates/context_gate.npz') as old:
            for k,v in state.items():np.testing.assert_array_equal(v,old[k])
        with np.load('report/round257/gates/weights.npz') as old:np.testing.assert_array_equal(w,old['context'])
        with np.load('report/round257/gates/quality_targets.npz') as old:np.testing.assert_array_equal(y,old['delta'])
    return dict(cv=cv,selected_alpha=float(state['alpha']),fit_queries=len(x),gate_sha256=sha256(path),weights_sha256=sha256(out/'weights.npy'),sources=sources,outer_labels_used=False,validation_exact=not a.full,weight_min=float(w.min()),weight_max=float(w.max()),weight_mean=float(w.mean()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--stage',choices=['pairs','oof','gate'],required=True);ap.add_argument('--index',type=int,default=0);ap.add_argument('--full',action='store_true');a=ap.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(False)
    start=time.monotonic();c=json.loads(a.config.read_text());q,path=load_queries(c,a.full)
    suffix=f"{a.index//2}_{['ce','focus'][a.index%2]}" if a.stage=='oof' else str(a.index)
    out=a.out/('full' if a.full else 'validation')/a.stage/suffix;out.mkdir(parents=True,exist_ok=False)
    result={'pairs':make_pair,'oof':make_oof,'gate':make_gate}[a.stage](a,c,q,out)
    result.update(status='passed',full=a.full,stage=a.stage,source_sha256=sha256(__file__),prepared=str(path.resolve()),prepared_sha256=sha256(path),seconds=time.monotonic()-start,job=os.environ['SLURM_JOB_ID'])
    dump(out/'results.json',result);print('COMPLETE',a.stage,a.full,a.index,result['seconds'],flush=True)


if __name__=='__main__':main()
