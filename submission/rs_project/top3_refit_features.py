"""Full-data OOF teachers for the frozen December 3 three-submission batch."""
import argparse,gc,json,os,time
from pathlib import Path
import numpy as np,torch
from .data import load_data,sha256
from .query_tabular import fit_preprocessing
from .neural_ranker import pack
from .top3_teacher import setup,train,dump
from .top3_deepset import feature_transform
from .objective_bag_refit import SelectedModel,predict,ideal_counts
ROOT=Path('report/submit_top3_20261203')
BASE=Path('report/round428_session/submit87')
PARENT=Path('results/objective_bag_20261130_v88')
SPECS=json.loads(Path('submission/configs/v88_fit.json').read_text())['members']
ALLOWED={0:[2,3,4,5],1:[3,4,5],2:[0,4,5],3:[0,1,5],4:[0,1,2,5],5:list(range(5))}
def base():
    for stage in ['validation','full']:
        p=BASE/stage/'features.npz';assert sha256(p)==json.loads((BASE/stage/'feature_audit.json').read_text())['sha256']
    original=np.load('report/round415/features.npz');replay=np.load(BASE/'validation/features.npz')
    for key in original.files:np.testing.assert_array_equal(original[key],replay[key])
    z=dict(np.load(BASE/'full/features.npz'));assert len(np.unique(z['groups']))==3660
    d=load_data('../data');length=np.bincount(d.users[d.train_rows],minlength=610)
    starts=np.stack([np.maximum(2,np.minimum(length-1,(length*f).astype(int))) for f in [.4,.5,.6,.7,.8]])
    ends=starts+np.minimum(length[None]-starts,np.ceil(starts*.25).astype(int));starts=np.vstack([starts,length]);ends=np.vstack([ends,np.bincount(d.users,minlength=610)])
    for f,other in ALLOWED.items():
        for j in other:assert np.all((ends[j]<=starts[f])|(ends[f]<=starts[j]))
    return z,d

def oof(index):
    spec=SPECS[index//6];fold=index%6;out=ROOT/'oof'/spec['name']/f'fold{fold}';out.mkdir(parents=True,exist_ok=False);start=time.monotonic();z,d=base();allowed=ALLOWED[fold]
    mu,sd,knots=fit_preprocessing(z['x'][np.isin(z['groups']//610,allowed)],bins=4);counts=np.bincount(z['groups']);x,y,mask=pack(z['x'],z['y'],counts,int(counts.max()),mu,sd);x=x.clamp(-10,10);ideal=ideal_counts(d,True);ids=np.concatenate([np.arange(f*610,(f+1)*610) for f in allowed]);held=slice(fold*610,(fold+1)*610);hx,hm=x[held],mask[held];values=[]
    for seed in [2020,2021,2022]:
        m=train(x,y,mask,ideal,ids,spec,seed,10);v=predict(m,hx,hm);p=out/f'seed{seed}.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},config=spec,mean=mu,std=sd,knots=knots,epochs=10,seed=seed,allowed_folds=allowed,held_fold=fold),p);saved=torch.load(p,weights_only=False,map_location='cpu');r=SelectedModel(spec).cuda();r.load_state_dict(saved['state_dict']);np.testing.assert_array_equal(v,predict(r,hx,hm));values.append(v[hm.cpu().numpy()]);del m,r;gc.collect();torch.cuda.empty_cache();print('OOF',spec['name'],fold,seed,flush=True)
    np.savez_compressed(out/'predictions.npz',scores=np.mean(values,0),groups=z['groups'][z['groups']//610==fold]);dump(out/'complete.json',dict(status='passed',allowed_folds=allowed,full_historical_queries=3660,checkpoint_exact=True,seconds=time.monotonic()-start,source_sha256=sha256(__file__),feature_sha256=sha256(BASE/'full/features.npz')))

def join():
    z,d=base();trainvalues=[];outervalues=[];audit=json.loads((PARENT/'independent_replay_audit.json').read_text())
    for spec in SPECS:
        vv=[]
        for fold in range(6):
            f=ROOT/'oof'/spec['name']/f'fold{fold}';assert json.loads((f/'complete.json').read_text())['status']=='passed';p=np.load(f/'predictions.npz');np.testing.assert_array_equal(p['groups'],z['groups'][z['groups']//610==fold]);vv.append(p['scores'])
        trainvalues.append(np.concatenate(vv));path=PARENT/'full'/spec['name']/'head.npz';assert sha256(path)==audit['artifacts'][str(path.resolve())];outervalues.append(np.load(path)['scores'][z['outer_users'],z['outer_items']])
    tr,ou=np.stack(trainvalues,1),np.stack(outervalues,1);z['x']=np.column_stack([z['x'],feature_transform(tr,z['groups'])]);z['outer_x']=np.column_stack([z['outer_x'],feature_transform(ou,z['outer_users'])]);out=ROOT/'full';out.mkdir(exist_ok=True);np.savez_compressed(out/'features120.npz',**z);dump(out/'features120_audit.json',dict(status='passed',sha256=sha256(out/'features120.npz'),queries=3660,fit_interactions=len(d.users),oof_target_exclusion=True,source_sha256=sha256(__file__)));print('FEATURES120_READY',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--join',action='store_true');a=p.parse_args();setup();join() if a.join else oof(a.index)
