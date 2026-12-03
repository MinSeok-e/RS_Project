"""Reconstruct the selected expanded pool, preserving old rows and imputing stack20."""
import gc,json,os,sys,time
from pathlib import Path
import numpy as np,torch
from threadpoolctl import threadpool_limits
from .data import load_data,sha256
from .top3_teacher import setup,dump
from .top3_imputation import transform as impute_transform
from . import pair_evidence as pair
from .submission_bases import full_context
from .linear_ae_features import features as linear_features
from .future_linear_fit import views
from .shared_residual import teacher_context
from .ensemble import transform
ROOT=Path('report/submit_top3_20261203');BASE=Path('report/round428_session/submit87')
def main():
    setup();start=time.monotonic();out=ROOT/'full/expanded_prepare';out.mkdir(parents=True,exist_ok=False);d=load_data('../data');z=dict(np.load('results/vae_probability_20261126_v78/full/calibration.npz'));legacy=torch.load('results/segmented_20261115T072129_1608539/full/head_inputs.pt',weights_only=False,map_location='cpu');mu,sd=np.asarray(legacy['mean']),np.asarray(legacy['std']);del legacy;old=dict(np.load(BASE/'full/features.npz'));isold=z['x'][:,53]>.5;isouter=z['outer_x'][:,53]>.5
    for key in ['groups','y','users']:np.testing.assert_array_equal(z[key][isold],old[key])
    for key in ['outer_users','outer_items']:np.testing.assert_array_equal(z[key][isouter],old[key])
    cols=np.r_[np.arange(39),53,54,55];q=pair.pack(z['x'][:,cols],z['y'],z['groups'],3660);oq=pair.pack(z['outer_x'][:,cols],np.zeros(len(z['outer_x']),np.float32),z['outer_users'],610);added=[];oadded=[]
    for kind in ['personal_pairwise','personal_quadratic_pairwise']:
        scores=np.zeros(q['mask'].shape,np.float32)
        for f in range(6):
            ck=torch.load(BASE/'full'/kind/f'fold{f}.pt',weights_only=True,map_location='cuda');sl=slice(f*610,(f+1)*610);scores[sl]=pair.logits(q['x'][sl],ck,kind).float().cpu().numpy()
        ck=torch.load(BASE/'full'/kind/'outer.pt',weights_only=True,map_location='cuda');oscores=pair.logits(oq['x'],ck,kind).float().cpu().numpy();added.append(pair.relative(scores,q['x'][:,:,39].numpy()>.5,q['mask'].numpy()));oadded.append(pair.relative(oscores,oq['x'][:,:,39].numpy()>.5,oq['mask'].numpy()))
    z['x']=np.column_stack([z['x'],*added,np.zeros((len(isold),48),np.float32)]);z['outer_x']=np.column_stack([z['outer_x'],*oadded,np.zeros((len(isouter),48),np.float32)]);np.testing.assert_array_equal(z['x'][isold,:60],old['x'][:,:60]);np.testing.assert_array_equal(z['outer_x'][isouter,:60],old['outer_x'][:,:60]);z['x'][isold,60:]=old['x'][:,60:];z['outer_x'][isouter,60:]=old['outer_x'][:,60:];del q,oq,old,added,oadded;gc.collect();torch.cuda.empty_cache()
    # Earlier historical candidates keep their fixed prefix teacher scores. Full-refit normalization changes.
    vv=np.load('report/round474/features.npz');vlegacy=torch.load('report/round44/prepared.pt',weights_only=False,map_location='cpu');vm,vs=np.asarray(vlegacy['mean']),np.asarray(vlegacy['std']);del vlegacy;gc.collect();cols=np.r_[60,np.arange(81,108)];hist=np.concatenate([vv['x'],vv['outer_x']]);hg=np.r_[vv['groups'],vv['outer_users']+3050];hy=np.r_[vv['y'],np.zeros(len(vv['outer_users']))];np.testing.assert_array_equal(hg,z['groups']);np.testing.assert_array_equal(hist[:,53]>.5,isold);np.testing.assert_array_equal(vv['outer_items'],z['outer_items'][:0]) if False else None
    raw=hist[:,cols]*vs[cols-60]+vm[cols-60];idx=np.flatnonzero(~isold);z['x'][np.ix_(idx,cols)]=(raw[idx]-mu[cols-60])/sd[cols-60];del hist,vv,raw;gc.collect()
    ctx=full_context(d);parent=Path('results/context_final_20261106T185911_2604594');ck=torch.load(parent/'teacher.pt',weights_only=False,map_location='cpu');t=teacher_context(ctx,parent/'teacher.pt');scores=views(ctx,ck['weight'],ck['active'],ck['config']['half_life'],ck['config']);total=np.load(parent/'residual_mean.npy');delta=np.full(d.shape,-1e6,np.float32);delta[:,t['active']]=total[:,t['active']]-scores['selected'][:,t['active']];u,i=z['outer_users'],z['outer_items'];eligible=~ctx.seen&ctx.active[None];vals=[np.log1p(ctx.x.sum(0))[i]]
    for ss in [scores['selected'],scores['all'],scores['recent5'],total,delta]:
        for a in [ss,transform(ss,eligible,'zscore'),transform(ss,eligible,'rrf')]:vals.append(a[u,i])
    raw=np.stack(vals,1).astype(np.float32);lc=np.r_[60,np.arange(81,96)];new=np.flatnonzero(~isouter);standard=(raw-mu[lc-60])/sd[lc-60];np.testing.assert_allclose(standard[isouter],z['outer_x'][isouter][:,lc],rtol=3e-5,atol=3e-5);z['outer_x'][np.ix_(new,lc)]=standard[new];del scores,total,delta,t,ck,raw;gc.collect();torch.cuda.empty_cache()
    with threadpool_limits(limits=2):raw,_=linear_features(ctx,u,i)
    standard=(raw-mu[36:48])/sd[36:48];np.testing.assert_allclose(standard[isouter],z['outer_x'][isouter,96:108],rtol=3e-5,atol=3e-5);z['outer_x'][new,96:108]=standard[new];del raw,standard,ctx;gc.collect();torch.cuda.empty_cache();print('EXPANDED_KNOWN_FEATURES_READY',flush=True)
    sys.path.insert(0,'/home/minseok/.local/rs-search-lightgbm-4.6.0');import lightgbm as lgb
    cols=np.r_[np.arange(53),np.arange(54,61),np.arange(81,108)];trainpred=[];outerpred=[];trainraw=z['x'][isold][:,[61,65,69,73]]*sd[[1,5,9,13]]+mu[[1,5,9,13]];outerraw=z['outer_x'][isouter][:,[61,65,69,73]]*sd[[1,5,9,13]]+mu[[1,5,9,13]];test=np.concatenate([z['x'][~isold][:,cols],z['outer_x'][~isouter][:,cols]])
    for j in range(4):
        ds=lgb.Dataset(z['x'][isold][:,cols],label=trainraw[:,j],weight=1/np.bincount(z['groups'][isold])[z['groups'][isold]],free_raw_data=False);config=dict(objective='regression_l2',metric='None',num_leaves=31,min_data_in_leaf=100,lambda_l2=1e-4,learning_rate=.05,feature_fraction=.9,bagging_fraction=.9,bagging_freq=1,max_bin=127,num_threads=2,verbosity=-1,deterministic=True,force_col_wise=True,seed=2020);model=lgb.train(config,ds,num_boost_round=300);pred=model.predict(test,num_threads=2);p=out/f'teacher{j}.txt';model.save_model(str(p));replay=lgb.Booster(model_file=str(p));np.testing.assert_array_equal(pred,replay.predict(test,num_threads=2));n=int((~isold).sum());trainpred.append(pred[:n].astype(np.float32));outerpred.append(pred[n:].astype(np.float32));print('IMPUTE',j,flush=True)
    impute_transform(z,'x',z['groups'],np.stack(trainpred,1),mu,sd,trainraw);impute_transform(z,'outer_x',z['outer_users'],np.stack(outerpred,1),mu,sd,outerraw);old=np.load(BASE/'full/features.npz');np.testing.assert_array_equal(z['x'][isold],old['x']);np.testing.assert_array_equal(z['outer_x'][isouter],old['outer_x']);assert np.isfinite(z['x']).all() and np.isfinite(z['outer_x']).all();np.savez_compressed(ROOT/'full/expanded108.npz',**z);dump(out/'complete.json',dict(status='passed',source_sha256=sha256(__file__),sha256=sha256(ROOT/'full/expanded108.npz'),old_features_exact=True,historical_queries=3660,seconds=time.monotonic()-start))
if __name__=='__main__':main()
