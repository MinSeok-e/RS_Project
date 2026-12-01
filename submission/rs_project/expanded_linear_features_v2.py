"""Recover fold-local linear signals for a fixed expanded ranking candidate pool."""
import argparse,gc,json,os
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .rerank import context,inner_context
from .linear_ae_features import features as linear_features
from . import pair_evidence as pair
from .io_utils import dump
from .vae_leaf_shrink import audited_parent

def prepare_stage(c,d,stage,output):
    full=stage=='full';nf=6 if full else 5;folder=output/stage
    folder.mkdir(parents=True,exist_ok=False)
    cache,cm,ca=audited_parent(c['calibration_parent'],d)
    parent,pm,pa=audited_parent(c['feature_parent'],d)
    candidate,_,candidate_audit=audited_parent(c['candidate_parent'],d)
    legacyroot=Path(c['legacy_parent']);legacy_audit=json.loads((legacyroot/'independent_replay_audit.json').read_text());assert legacy_audit['status']=='passed'
    inputs={};parent_inputs=json.loads((parent/'input_hashes.json').read_text())
    checkpoints={r['checkpoint']:r['checkpoint_sha256'] for r in pm['rankers']}
    def verified(path,expected):
        path=Path(path);actual=sha256(path);assert actual==expected,str(path)
        inputs[str(path.resolve())]=actual;return path
    path=cache/stage/'calibration.npz';verified(path,ca['artifacts'][str(path.resolve())]);z=dict(np.load(path))
    oldfolder=Path(c['old_feature_directory'])/stage;oldpath=oldfolder/'features.npz'
    verified(oldpath,parent_inputs[str(oldpath.resolve())]);prior=dict(np.load(oldpath))
    old=z['x'][:,53]>.5;oo=z['outer_x'][:,53]>.5
    q=pair.pack(z['x'][:,np.r_[np.arange(39),53,54,55]],z['y'],z['groups'],nf*610)
    oq=pair.pack(z['outer_x'][:,np.r_[np.arange(39),53,54,55]],np.zeros(len(z['outer_x']),np.float32),z['outer_users'],610)
    additions=[];outer_additions=[]
    for kind in ['personal_pairwise','personal_quadratic_pairwise']:
        oof=np.zeros(q['mask'].shape,np.float32)
        for f in range(nf):
            path=oldfolder/kind/f'fold{f}.pt';verified(path,checkpoints[str(path.resolve())])
            ck=torch.load(path,weights_only=True,map_location='cuda');ix=slice(f*610,(f+1)*610)
            oof[ix]=pair.logits(q['x'][ix],ck,kind).float().cpu().numpy()
        path=oldfolder/kind/'outer.pt';verified(path,checkpoints[str(path.resolve())])
        ck=torch.load(path,weights_only=True,map_location='cuda');v=pair.logits(oq['x'],ck,kind).float().cpu().numpy()
        additions.append(pair.relative(oof,q['x'][:,:,39].numpy()>.5,q['mask'].numpy()))
        outer_additions.append(pair.relative(v,oq['x'][:,:,39].numpy()>.5,oq['mask'].numpy()))
        print('PAIR_REPLAY',stage,kind,flush=True)
    first=np.column_stack([z['x'],*additions]);ofirst=np.column_stack([z['outer_x'],*outer_additions])
    for key in ['y','groups','users']:np.testing.assert_array_equal(z[key][old],prior[key])
    for key in ['outer_users','outer_items']:np.testing.assert_array_equal(z[key][oo],prior[key])
    np.testing.assert_array_equal(first[old],prior['x'][:,:60]);np.testing.assert_array_equal(ofirst[oo],prior['outer_x'][:,:60])
    x=np.zeros((len(first),108),np.float32);ox=np.zeros((len(ofirst),108),np.float32)
    x[:,:60]=first;ox[:,:60]=ofirst;x[old,60:]=prior['x'][:,60:];ox[oo,60:]=prior['outer_x'][:,60:]
    z.update(x=x,outer_x=ox)
    del q,oq,first,ofirst,prior,additions,outer_additions,ck;gc.collect();torch.cuda.empty_cache()
    path=candidate/stage/'prepared.pt';verified(path,candidate_audit['artifacts'][str(path.resolve())])
    q=torch.load(path,map_location='cpu',weights_only=False);b=q['train'];pool=b['pool'].numpy()
    np.testing.assert_array_equal(np.nonzero(pool)[0],z['groups']);np.testing.assert_array_equal(b['truth'].numpy()[pool],z['y'])
    items=b['items'].numpy()[pool].copy();np.testing.assert_array_equal(q['outer']['items'].numpy()[q['outer']['pool'].numpy()],z['outer_items'])
    del q,b;gc.collect()
    path=legacyroot/'full/head_inputs.pt' if full else Path('report/round44/prepared.pt')
    if full:verified(path,legacy_audit['artifacts'][str(path.resolve())])
    else:inputs[str(path.resolve())]=sha256(path)
    q=torch.load(path,map_location='cpu',weights_only=False);mu=np.asarray(q['mean'])[36:48];sd=np.asarray(q['std'])[36:48]
    del q;gc.collect();proof=[]
    contexts=[(.4,False),(.5,False),(.6,False),(.7,False),(.8,False)]
    if full:contexts.append((None,False))
    contexts.append((None,True))
    with threadpool_limits(limits=2):
        for fold,(fraction,outer) in enumerate(contexts):
            rows=np.arange(len(d.users)) if full and outer else d.train_rows
            ctx=inner_context(d,fraction) if fraction is not None else context(d,rows,[])
            if not (full and outer):assert not np.intersect1d(ctx.data.train_rows,d.valid_rows).size
            ix=np.arange(len(z['outer_users'])) if outer else np.flatnonzero(z['groups']//610==fold)
            us=z['outer_users'] if outer else z['users'][ix];it=z['outer_items'] if outer else items[ix]
            key='outer_x' if outer else 'x';isold=z[key][ix,53]>.5
            raw,names=linear_features(ctx,us,it);values=(raw-mu)/sd
            before=z[key][ix[isold],96:108].copy()
            np.testing.assert_allclose(values[isold],before,atol=1e-5,rtol=1e-5)
            z[key][ix[~isold],96:108]=values[~isold]
            np.testing.assert_array_equal(z[key][ix[isold],96:108],before)
            proof.append(dict(fold=fold,outer=outer,fit_rows=len(ctx.data.train_rows),max_old_error=float(np.abs(values[isold]-before).max()),new_rows=int((~isold).sum())))
            print('LINEAR_RECOVERY',stage,proof[-1],flush=True)
    if not full:
        expected=dict(np.load(c['selected_features']))
        assert z.keys()==expected.keys()
        for key in z:np.testing.assert_array_equal(z[key],expected[key])
        inputs[str(Path(c['selected_features']).resolve())]=sha256(c['selected_features'])
        del expected
    assert np.isfinite(z['x']).all() and np.isfinite(z['outer_x']).all()
    np.savez_compressed(folder/'features.npz',**z)
    dump(folder/'feature_audit.json',dict(status='passed',sha256=sha256(folder/'features.npz'),historical_queries=nf*610,validation_exact=not full,pair_features_replayed=True,linear_recovery=proof,source_sha256=sha256(__file__),input_hashes=inputs,no_v88_scores=True))
    print('FEATURES_PASSED',stage,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['validation','full'],required=True);a=p.parse_args()
    assert os.getenv('SLURM_JOB_ID');torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    prepare_stage(json.loads(a.config.read_text()),load_data('../data'),a.stage,a.out)
if __name__=='__main__':main()
